#!/usr/bin/env python3
"""P3 Controlled Spatial Simulation, Factorial Calibration Audit, Matched-Ridge Baseline,
and W5 Common-Scale Decomposition on Real Held-Out Human Tumor Geometry.

Evaluates:
1. 8-World Real-Geometry Benchmark (250 Monte Carlo replicates per world = 2,000 simulated tissues)
   on 100,984 real Xenium RCC cell coordinates (14,360 eligible tumor receivers), comparing:
     - Naive_LR_Score
     - Conflated_Total_ClosedL
     - Disk_State_NoBleedGuard
     - Unbuffered_Shuffled_DML
     - ContactDrop_Restricted_Ring
     - Matched_OLS_SameTarget (single-fit composition-adjusted OLS on identical target & covariates)
     - Matched_Ridge_SameTarget (single-fit composition-adjusted RidgeCV on identical target & covariates)
     - SpatialCausal_Buffered_CVRidge (2D-buffered DML with RidgeCV nuisances + shifted-block SE)
     - SpatialCausal_Legacy_StripHGBT (submitted v2.0 1D-strip raw-HGBT DML + single-grid block SE)
     - SpatialCausal_v2_Buffered (2D-buffered CV-stacked linear+HGBT DML + shifted-block SE + Delta_hat SE)
     - Always_Zero
2. Factorial Calibration Benchmark (`factorial_calibration_benchmark.csv`, 250 replicates/cell):
   Separating split strategy (Random KFold vs 1D Strip Buffered vs 2D Interleaved Buffered vs Single-Fit),
   nuisance regularization (Oracle vs Raw HGBT vs CV-Ridge vs CV-Stacked Linear+HGBT),
   variance estimator (Cell IID vs Single-Grid Block vs Shifted Macro-Block), and spatial range/block grid.
3. W5 Common-Scale Collider vs Scale-Change Accounting (`w5_common_scale_decomposition.csv`):
   Exporting raw slopes, raw SEs, exposure SDs, outcome SDs, within-subset 1-SD slopes, and common
   full-cohort-SD standardized slopes across all 250 W5 replicates.
"""
from __future__ import annotations
import os, sys, time, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("TMPDIR", str(Path(os.environ.get("SPATIALCAUSAL_CACHE", "/tmp"))))

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
sys.path.insert(0, str(PAPER_DIR / "package"))
OLD_PRELIM = PAPER_DIR.parent.parent / "shared" / "prelim_code"
sys.path.append(str(OLD_PRELIM))

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

from spatialcausal import (
    assign_spatial_blocks,
    build_buffered_spatial_cv,
    cluster_robust_covariance,
    shifted_spatial_block_covariance,
    fit_and_gate_surrogate,
    fit_sender_state_shift,
)
from spatialcausal.estimands import _fit_nuisance_reg

OUT_DIR = PAPER_DIR / "analyses" / "p3_simulation_benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sample_spatial_gp_rff(xy: np.ndarray, length_scale_um: float, rng: np.random.Generator, n_features: int = 250) -> np.ndarray:
    """Fast exact spectral-density Random Fourier Features for stationary isotropic Gaussian fields on R^2."""
    omega = rng.normal(0.0, 1.0 / max(length_scale_um, 1.0), size=(2, n_features))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
    proj = xy @ omega + phase[None, :]
    field = np.sqrt(2.0 / n_features) * np.sum(np.cos(proj), axis=1)
    return ((field - np.mean(field)) / max(np.std(field), 1e-8)).astype(np.float64)


def build_geometry_fixture():
    """Extract contiguous 3.8mm x 3.8mm human tumor subregion (100,984 cells; 14,360 eligible receivers) from Xenium RCC."""
    import phase2_exposure_effect as p2
    import common
    bundle, ann, _ = p2.load_phase1()
    xy = bundle["spatial"].astype(np.float32)
    ctypes = bundle["cell_types"].astype(str)
    area = ann["cell_area"].to_numpy(dtype=np.float32)

    win = (xy[:, 0] >= 2000) & (xy[:, 0] <= 5800) & (xy[:, 1] >= 1500) & (xy[:, 1] <= 5300)
    xy_w = xy[win]
    ct_w = ctypes[win]
    ar_w = area[win]
    type_order = [t for t in common.TYPE_ORDER]

    rec_mask = ct_w == "tumor_epithelial"
    snd_mask = ct_w == "T_cell"
    rec_idx = np.where(rec_mask)[0]

    nn = NearestNeighbors(algorithm="ball_tree", leaf_size=40).fit(xy_w)
    dists, neighs = nn.radius_neighbors(xy_w[rec_idx], radius=75.0, return_distance=True)

    K = len(type_order)
    tmap = {t: i for i, t in enumerate(type_order)}
    tc = np.array([tmap.get(t, -1) for t in ct_w], dtype=np.int32)
    s_col = tmap["T_cell"]
    endo_col = tmap["endothelial"]

    n_rec = len(rec_idx)
    ring_snd_lists = []
    cont_snd_lists = []
    ring_comp = np.zeros((n_rec, K), dtype=np.float64)
    disk_comp = np.zeros((n_rec, K), dtype=np.float64)
    n_ring_tot = np.zeros(n_rec, dtype=np.int32)
    n_disk_tot = np.zeros(n_rec, dtype=np.int32)

    for i, (arr, d) in enumerate(zip(neighs, dists)):
        g_self = rec_idx[i]
        m_ns = arr != g_self
        arr, d = arr[m_ns], d[m_ns]
        n_disk_tot[i] = len(arr)
        if len(arr) > 0:
            vtc = tc[arr][tc[arr] >= 0]
            if len(vtc):
                disk_comp[i] = np.bincount(vtc, minlength=K) / float(len(arr))
        c_arr = arr[d <= 15.0]
        r_arr = arr[(d > 15.0) & (d <= 75.0)]
        n_ring_tot[i] = len(r_arr)
        if len(r_arr) > 0:
            vtc_r = tc[r_arr][tc[r_arr] >= 0]
            if len(vtc_r):
                ring_comp[i] = np.bincount(vtc_r, minlength=K) / float(len(r_arr))
        cont_snd_lists.append(c_arr[snd_mask[c_arr]])
        ring_snd_lists.append(r_arr[snd_mask[r_arr]])

    n_ring_snd = np.array([len(x) for x in ring_snd_lists], dtype=np.int32)
    n_cont_snd = np.array([len(x) for x in cont_snd_lists], dtype=np.int32)
    elig = (n_ring_tot >= 5) & (n_ring_snd >= 2)
    elig_idx = np.where(elig)[0]
    n_el = len(elig_idx)
    n_all = len(xy_w)

    # Precompute sparse sender-averaging matrices on elig_idx for blazing-fast exact evaluation
    rr_r, cc_r, vv_r = [], [], []
    rr_c, cc_c, vv_c = [], [], []
    rr_d, cc_d, vv_d = [], [], []
    rr_dtot, cc_dtot, vv_dtot = [], [], []
    for loc_i, r_i in enumerate(elig_idx):
        rl = ring_snd_lists[r_i]
        cl = cont_snd_lists[r_i]
        dl = np.concatenate([rl, cl])
        if len(rl):
            rr_r.extend([loc_i] * len(rl)); cc_r.extend(rl); vv_r.extend([1.0 / len(rl)] * len(rl))
        if len(cl):
            rr_c.extend([loc_i] * len(cl)); cc_c.extend(cl); vv_c.extend([1.0 / len(cl)] * len(cl))
        if len(dl):
            rr_d.extend([loc_i] * len(dl)); cc_d.extend(dl); vv_d.extend([1.0 / len(dl)] * len(dl))
            denom_d = max(int(n_disk_tot[r_i]), 1)
            rr_dtot.extend([loc_i] * len(dl)); cc_dtot.extend(dl); vv_dtot.extend([1.0 / denom_d] * len(dl))

    xy_el = xy_w[rec_idx[elig_idx]].astype(np.float64)
    sid_el = np.repeat("sim_donor1", n_el)

    # Precompute buffered CV plans and block assignments ONCE on fixed eligible geometry!
    plan_2d_550 = build_buffered_spatial_cv(xy_el, sid_el, 75.0, extra_buffer_um=50.0, block_size_um=550.0, n_splits=4, partition_mode="interleaved_2d")
    plan_strip_550 = build_buffered_spatial_cv(xy_el, sid_el, 75.0, extra_buffer_um=50.0, block_size_um=550.0, n_splits=4, partition_mode="strip_1d")
    plan_2d_350 = build_buffered_spatial_cv(xy_el, sid_el, 75.0, extra_buffer_um=50.0, block_size_um=350.0, n_splits=4, partition_mode="interleaved_2d")
    plan_2d_750 = build_buffered_spatial_cv(xy_el, sid_el, 75.0, extra_buffer_um=50.0, block_size_um=750.0, n_splits=4, partition_mode="interleaved_2d")

    return {
        "xy_all": xy_w,
        "rec_idx": rec_idx,
        "elig": elig,
        "elig_idx": elig_idx,
        "xy_el": xy_el,
        "sid_el": sid_el,
        "log_area_el": np.log1p(np.maximum(ar_w[rec_idx[elig_idx]], 1.0)).astype(np.float64),
        "ring_comp_el": ring_comp[elig_idx],
        "disk_comp_el": disk_comp[elig_idx],
        "n_ring_snd_el": n_ring_snd[elig_idx],
        "n_cont_snd_el": n_cont_snd[elig_idx],
        "M_ring": sparse.csr_matrix((vv_r, (rr_r, cc_r)), shape=(n_el, n_all)),
        "M_cont": sparse.csr_matrix((vv_c, (rr_c, cc_c)), shape=(n_el, n_all)),
        "M_disk": sparse.csr_matrix((vv_d, (rr_d, cc_d)), shape=(n_el, n_all)),
        "M_disk_tot": sparse.csr_matrix((vv_dtot, (rr_dtot, cc_dtot)), shape=(n_el, n_all)),
        "s_col": s_col,
        "endo_col": endo_col,
        "plan_2d_550": plan_2d_550,
        "plan_strip_550": plan_strip_550,
        "plan_2d_350": plan_2d_350,
        "plan_2d_750": plan_2d_750,
        "cids_350": assign_spatial_blocks(xy_el, sid_el, 350.0),
        "cids_550": assign_spatial_blocks(xy_el, sid_el, 550.0),
        "cids_750": assign_spatial_blocks(xy_el, sid_el, 750.0),
    }


GLOBAL_GEO = None


def _init_worker(geo):
    global GLOBAL_GEO
    GLOBAL_GEO = geo


def _eval_from_residuals(exp, y, a_tilde, y_tilde, xy, sid, cids_grid, block_size_um, se_mode="shifted_blocks", delta_override=None, delta_se=0.0):
    exp_sd = float(np.std(exp, ddof=1))
    out_sd = float(np.std(y, ddof=1))
    delta = exp_sd if delta_override is None else float(delta_override)
    var_raw = float(np.var(exp, ddof=1))
    var_res = float(np.var(a_tilde, ddof=1))
    r2_oof = float(1.0 - var_res / max(var_raw, 1e-12))
    if r2_oof >= 0.95 or var_res < 1e-8:
        return {
            "evaluable": False, "est": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan,
            "pval": np.nan, "raw_slope": np.nan, "raw_se": np.nan, "exp_sd": exp_sd, "out_sd": out_sd,
        }
    denom = float(np.mean(a_tilde ** 2))
    beta = float(np.mean(a_tilde * y_tilde) / denom)
    psi_beta = a_tilde * (y_tilde - beta * a_tilde) / denom
    if se_mode == "cell_iid":
        n = len(y)
        var_b = float(np.var(psi_beta, ddof=1)) / float(n)
        df = max(n - 1, 1)
    elif se_mode == "single_grid":
        var_b = max(float(cluster_robust_covariance(psi_beta, cids_grid)[0, 0]), 0.0)
        df = max(len(np.unique(cids_grid)) - 1, 1)
    else:
        cov_m, g_eff = shifted_spatial_block_covariance(psi_beta, xy, sid, block_size_um=block_size_um)
        var_b = max(float(cov_m[0, 0]), 0.0)
        df = max(g_eff - 1, 1)
    raw_se = float(np.sqrt(var_b))
    eff = float(delta * beta)
    var_eff = (delta ** 2) * var_b + (beta ** 2) * (delta_se ** 2) + var_b * (delta_se ** 2)
    se = float(np.sqrt(max(var_eff, 0.0)))
    t_crit = float(stats.t.ppf(0.975, df=df))
    pval = float(2.0 * stats.t.sf(abs(eff) / max(se, 1e-12), df=df))
    return {
        "evaluable": True, "est": eff, "se": se,
        "ci_low": eff - t_crit * se, "ci_high": eff + t_crit * se, "pval": pval,
        "raw_slope": beta, "raw_se": raw_se, "exp_sd": exp_sd, "out_sd": out_sd,
    }


def _crossfit_with_plan(exp, y, H, plan, nuisance_method, seed):
    at = np.zeros_like(exp)
    yt = np.zeros_like(y)
    for fold in plan.folds:
        tr, te = fold.train_idx, fold.test_idx
        at[te] = exp[te] - _fit_nuisance_reg(H[tr], exp[tr], H[te], nuisance_method, seed + fold.fold_id)
        yt[te] = y[te] - _fit_nuisance_reg(H[tr], y[tr], H[te], nuisance_method, seed + 100 + fold.fold_id)
    return at, yt


def _pack_row(world, rep, method, true_tau, res):
    ev = bool(res["evaluable"])
    ci_w = float(res["ci_high"] - res["ci_low"]) if ev else np.nan
    return {
        "world": world,
        "rep": rep,
        "method": method,
        "true_tau": true_tau,
        "evaluable": ev,
        "est": res["est"] if ev else np.nan,
        "se": res["se"] if ev else np.nan,
        "ci_low": res["ci_low"] if ev else np.nan,
        "ci_high": res["ci_high"] if ev else np.nan,
        "ci_width": ci_w,
        "covered": bool(res["ci_low"] <= true_tau <= res["ci_high"]) if ev else np.nan,
        "sig_call": bool(ev and res["pval"] < 0.05),
        "raw_slope": res["raw_slope"],
        "raw_se": res["raw_se"],
        "exposure_sd": res["exp_sd"],
        "outcome_sd": res["out_sd"],
    }


def run_one_replicate(task: tuple[str, int]) -> tuple[list[dict], list[dict], list[dict]]:
    world, rep = task
    geo = GLOBAL_GEO
    rng = np.random.default_rng(10_000 * (hash(world) % 997) + rep)

    xy_all = geo["xy_all"]
    n_all = len(xy_all)
    elig_idx = geo["elig_idx"]
    n_el = len(elig_idx)
    xy_el = geo["xy_el"]
    sid_el = geo["sid_el"]

    U_meso = sample_spatial_gp_rff(xy_all, 150.0, rng)
    eps_rec = rng.normal(0.0, 0.85, size=len(geo["rec_idx"]))
    Z_all = 0.45 * U_meso + rng.normal(0.0, 0.90, size=n_all)

    rs_el = geo["M_ring"] @ Z_all
    cs_el = geo["M_cont"] @ Z_all
    ds_el = geo["M_disk"] @ Z_all
    rs_sd = float(np.std(rs_el, ddof=1))
    rs_norm = (rs_el - np.mean(rs_el)) / max(rs_sd, 1e-8)

    pi_t_el = geo["ring_comp_el"][:, geo["s_col"]]
    pi_sd = float(np.std(pi_t_el, ddof=1))
    pi_norm = (pi_t_el - np.mean(pi_t_el)) / max(pi_sd, 1e-8)

    true_tau = 0.0
    contact_free_override = None
    oracle_m_a = None
    oracle_m_y = None
    z_for_naive = Z_all

    if world == "W1_State_Positive":
        true_tau = 0.25
        g0 = 0.35 * pi_norm + 0.25 * geo["log_area_el"]
        y_el = 0.25 * rs_norm + g0 + eps_rec[elig_idx]
        # Conditional on H, only cont_state correlates slightly with rs_el via U_meso; g0 is exact baseline part of E[Y|A,H]
        oracle_m_a = LinearRegression().fit(np.column_stack([cs_el, geo["n_cont_snd_el"] > 0]), rs_el).predict(np.column_stack([cs_el, geo["n_cont_snd_el"] > 0]))
        oracle_m_y = 0.25 * ((oracle_m_a - np.mean(rs_el)) / rs_sd) + g0
    elif world == "W2_Sharp_Null_Homophily":
        true_tau = 0.0
        U_short = sample_spatial_gp_rff(xy_all, 60.0, rng)
        Z_all_h = 0.65 * U_short + 0.50 * U_meso + rng.normal(0.0, 0.7, size=n_all)
        z_for_naive = Z_all_h
        rs_el = geo["M_ring"] @ Z_all_h
        cs_el = geo["M_cont"] @ Z_all_h
        ds_el = geo["M_disk"] @ Z_all_h
        rs_sd = float(np.std(rs_el, ddof=1))
        rs_norm = (rs_el - np.mean(rs_el)) / max(rs_sd, 1e-8)
        g0 = 0.45 * pi_norm + 0.30 * geo["log_area_el"]
        y_el = g0 + 0.65 * sample_spatial_gp_rff(xy_el, 90.0, rng) + 0.5 * eps_rec[elig_idx]
        oracle_m_a = LinearRegression().fit(np.column_stack([cs_el, geo["n_cont_snd_el"] > 0]), rs_el).predict(np.column_stack([cs_el, geo["n_cont_snd_el"] > 0]))
        oracle_m_y = g0
    elif world == "W3_Abundance_Only_No_State":
        true_tau = 0.0
        g0 = 0.35 * pi_norm + 0.20 * geo["log_area_el"]
        y_el = g0 + eps_rec[elig_idx]
        oracle_m_a = LinearRegression().fit(np.column_stack([cs_el, geo["n_cont_snd_el"] > 0]), rs_el).predict(np.column_stack([cs_el, geo["n_cont_snd_el"] > 0]))
        oracle_m_y = g0
    elif world == "W4_Lateral_Contact_Bleed":
        true_tau = 0.0
        has_c = (geo["n_cont_snd_el"] > 0).astype(float)
        bleed_term = 0.45 * has_c * cs_el + 0.25 * geo["n_cont_snd_el"] * 0.15
        g0 = bleed_term + 0.20 * pi_norm
        y_el = g0 + eps_rec[elig_idx]
        oracle_m_a = LinearRegression().fit(np.column_stack([cs_el, has_c]), rs_el).predict(np.column_stack([cs_el, has_c]))
        oracle_m_y = g0
    elif world == "W5_Collider_Recruitment":
        true_tau = 0.25
        I_lat = rng.normal(0.0, 1.0, size=n_el)
        logit_c = -0.3 + 1.4 * I_lat + 1.4 * rs_norm
        sim_contact = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit_c)))
        contact_free_override = sim_contact == 0
        g0 = 0.20 * pi_norm
        y_el = 0.25 * rs_norm + 0.90 * I_lat + g0 + 0.5 * eps_rec[elig_idx]
        oracle_m_a = np.repeat(np.mean(rs_el), n_el)
        oracle_m_y = 0.25 * 0.0 + g0
    elif world in ("W6_Weak_Surrogate_Null", "W7_Strong_Surrogate_Pos"):
        is_strong = world == "W7_Strong_Surrogate_Pos"
        true_tau = 0.25 if is_strong else 0.0
        p_genes = 40
        X_tr = rng.normal(size=(600, p_genes))
        y_tr_g = rng.binomial(1, 0.5, size=600)
        X_ga = rng.normal(size=(400, p_genes))
        b_ga = rng.binomial(1, 0.5, size=400)
        y_ga_g = rng.binomial(1, np.where(b_ga == 1, 0.65, 0.35))
        if is_strong:
            X_tr[:, :8] += 1.65 * y_tr_g[:, None]
            X_ga[:, :8] += 1.65 * y_ga_g[:, None]
        X_tr[:, 8] += 1.0 * rng.binomial(1, 0.5, size=600)
        X_ga[:, 8] += 1.2 * b_ga

        gate = fit_and_gate_surrogate(X_tr, y_tr_g, X_ga, y_ga_g, b_ga, world, is_blank_or_control=not is_strong)
        snd_guides = rng.binomial(1, 0.50, size=n_all)
        X_eval_snd = rng.normal(size=(n_all, p_genes))
        X_eval_snd[:, 8] += 0.8 * U_meso
        if is_strong:
            X_eval_snd[:, :8] += 1.65 * snd_guides[:, None]
        surr_score_all = X_eval_snd @ gate.weights + gate.intercept
        rs_surr = geo["M_ring"] @ surr_score_all
        g_frac_el = geo["M_ring"] @ snd_guides.astype(np.float64)

        b_dum_ga = b_ga[:, None].astype(float)
        s_ga_raw = X_ga @ gate.weights + gate.intercept
        s_ga_res = s_ga_raw - b_dum_ga @ np.linalg.lstsq(b_dum_ga, s_ga_raw, rcond=None)[0]
        var_within_ga = float(np.mean([np.var(s_ga_res[y_ga_g == 1], ddof=1), np.var(s_ga_res[y_ga_g == 0], ddof=1)]))
        mean_k_ring = float(np.mean(geo["n_ring_snd_el"]))
        var_signal_ring = (gate.oos_shift_delta ** 2) * 0.25 / max(mean_k_ring, 1.0)
        var_noise_ring = var_within_ga / max(mean_k_ring, 1.0)
        rel_factor = float(np.clip((var_signal_ring + var_noise_ring) / max(var_signal_ring, 1e-6), 1.0, 4.0)) if gate.passed_gate else 1.0

        y_el = true_tau * g_frac_el + 0.40 * U_meso[geo["rec_idx"][elig_idx]] + 0.35 * eps_rec[elig_idx]
        H_cov = np.column_stack([geo["log_area_el"], geo["ring_comp_el"], geo["n_ring_snd_el"]])

        d_scale = gate.oos_shift_delta * rel_factor if abs(gate.oos_shift_delta) > 1e-4 else float(np.std(rs_surr, ddof=1))
        # First-stage SE propagation for d_scale = Delta_hat + 4 * var_within_ga / Delta_hat (delta method on Gate!)
        if gate.passed_gate and abs(gate.oos_shift_delta) > 1e-4:
            deriv_d = 1.0 - (4.0 * var_within_ga) / max(gate.oos_shift_delta ** 2, 1e-6)
            d_scale_se = abs(deriv_d) * float(gate.oos_shift_se)
        else:
            d_scale_se = 0.0

        at_u, yt_u = _crossfit_with_plan(rs_surr, y_el, H_cov, geo["plan_2d_550"], "cv_ridge", rep)
        res_ungated_cond = _eval_from_residuals(rs_surr, y_el, at_u, yt_u, xy_el, sid_el, geo["cids_550"], 550.0, "shifted_blocks", d_scale, 0.0)
        res_v2_prop = _eval_from_residuals(rs_surr, y_el, at_u, yt_u, xy_el, sid_el, geo["cids_550"], 550.0, "shifted_blocks", d_scale, d_scale_se)
        res_legacy = _eval_from_residuals(rs_surr, y_el, *_crossfit_with_plan(rs_surr, y_el, H_cov, geo["plan_strip_550"], "ridge_fixed10", rep), xy_el, sid_el, geo["cids_550"], 550.0, "single_grid", d_scale, 0.0)

        abstain_dict = {"evaluable": False, "est": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "pval": np.nan, "raw_slope": np.nan, "raw_se": np.nan, "exp_sd": float(np.std(rs_surr, ddof=1)), "out_sd": float(np.std(y_el, ddof=1))}
        rows_w67 = [
            _pack_row(world, rep, "Ungated_Surrogate_DML", true_tau, res_ungated_cond),
            _pack_row(world, rep, "SpatialCausal_Legacy_StripHGBT", true_tau, res_legacy if gate.passed_gate else abstain_dict),
            _pack_row(world, rep, "SpatialCausal_v2_Buffered", true_tau, res_v2_prop if gate.passed_gate else abstain_dict),
            {"world": world, "rep": rep, "method": "Always_Zero", "true_tau": true_tau, "evaluable": True, "est": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "ci_width": 0.0, "covered": (true_tau == 0.0), "sig_call": False, "raw_slope": 0.0, "raw_se": 0.0, "exposure_sd": float(np.std(rs_surr, ddof=1)), "outcome_sd": float(np.std(y_el, ddof=1))},
        ]
        return rows_w67, [], []
    elif world == "W8_P12_MicroNiche_Ceiling":
        true_tau = 0.0
        U_micro = sample_spatial_gp_rff(xy_all, 20.0, rng)
        Z_micro = 0.80 * U_micro + rng.normal(0.0, 0.6, size=n_all)
        z_for_naive = Z_micro
        rs_el = geo["M_ring"] @ Z_micro
        cs_el = geo["M_cont"] @ Z_micro
        ds_el = geo["M_disk"] @ Z_micro
        rs_sd = float(np.std(rs_el, ddof=1))
        rs_norm = (rs_el - np.mean(rs_el)) / max(rs_sd, 1e-8)
        y_el = 0.75 * U_micro[geo["rec_idx"][elig_idx]] + 0.5 * eps_rec[elig_idx]
    else:
        raise ValueError(world)

    H_ring_closed = np.column_stack([
        geo["log_area_el"],
        geo["ring_comp_el"],
        geo["n_ring_snd_el"],
        geo["n_cont_snd_el"],
        cs_el if contact_free_override is None else np.zeros(n_el),
    ])
    H_disk_closed = np.column_stack([geo["log_area_el"], geo["disk_comp_el"]])

    out = []

    # 1. Naive LR / spatial co-expression contrast
    pos_z = np.maximum(z_for_naive - np.min(z_for_naive), 0.0)
    tot_disk = geo["M_disk_tot"] @ pos_z
    td_sd = float(np.std(tot_disk, ddof=1))
    td_norm = (tot_disk - np.mean(tot_disk)) / max(td_sd, 1e-8)
    b_naive = float(np.mean(td_norm * y_el))
    se_naive = float(np.std(y_el - b_naive * td_norm, ddof=1) / np.sqrt(n_el))
    out.append({
        "world": world, "rep": rep, "method": "Naive_LR_Score", "true_tau": true_tau,
        "evaluable": True, "est": b_naive, "se": se_naive,
        "ci_low": b_naive - 1.96 * se_naive, "ci_high": b_naive + 1.96 * se_naive, "ci_width": 2 * 1.96 * se_naive,
        "covered": abs(b_naive - true_tau) <= 1.96 * se_naive,
        "sig_call": abs(b_naive) / max(se_naive, 1e-8) > 1.96,
        "raw_slope": b_naive / max(td_sd, 1e-8), "raw_se": se_naive / max(td_sd, 1e-8),
        "exposure_sd": td_sd, "outcome_sd": float(np.std(y_el, ddof=1)),
    })

    # 2. Conflated Total Exposure + Closed L
    conf_exp = pi_t_el * (rs_el - np.min(rs_el) + 0.5)
    at_c, yt_c = _crossfit_with_plan(conf_exp, y_el, H_ring_closed, geo["plan_2d_550"], "cv_ridge", rep)
    out.append(_pack_row(world, rep, "Conflated_Total_ClosedL", true_tau, _eval_from_residuals(conf_exp, y_el, at_c, yt_c, xy_el, sid_el, geo["cids_550"], 550.0)))

    # 3. Disk Conditional State (no bleed guard)
    at_d, yt_d = _crossfit_with_plan(ds_el, y_el, H_disk_closed, geo["plan_2d_550"], "cv_ridge", rep)
    out.append(_pack_row(world, rep, "Disk_State_NoBleedGuard", true_tau, _eval_from_residuals(ds_el, y_el, at_d, yt_d, xy_el, sid_el, geo["cids_550"], 550.0)))

    # 4. Unbuffered Shuffled KFold State DML (random cell KFold + iid SE)
    kf = KFold(n_splits=4, shuffle=True, random_state=rep)
    at_u = np.zeros(n_el); yt_u = np.zeros(n_el)
    for f_i, (tr, te) in enumerate(kf.split(H_ring_closed)):
        at_u[te] = rs_el[te] - HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=31, random_state=rep + f_i).fit(H_ring_closed[tr], rs_el[tr]).predict(H_ring_closed[te])
        yt_u[te] = y_el[te] - HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=31, random_state=rep + 50 + f_i).fit(H_ring_closed[tr], y_el[tr]).predict(H_ring_closed[te])
    out.append(_pack_row(world, rep, "Unbuffered_Shuffled_DML", true_tau, _eval_from_residuals(rs_el, y_el, at_u, yt_u, xy_el, sid_el, geo["cids_550"], 550.0, "cell_iid")))

    # 5. Contact-Drop Restricted Ring
    cf_m = (geo["n_cont_snd_el"] == 0) if contact_free_override is None else contact_free_override
    sh_cf = fit_sender_state_shift(
        rs_el[cf_m], y_el[cf_m], H_ring_closed[cf_m, :-2], xy_el[cf_m], sid_el[cf_m],
        max_exposure_radius_um=75.0, nuisance_method="cv_ridge", block_size_um=550.0, n_splits=4, seed=rep,
    )
    out.append({
        "world": world, "rep": rep, "method": "ContactDrop_Restricted_Ring", "true_tau": true_tau,
        "evaluable": sh_cf.evaluable, "est": sh_cf.effect, "se": sh_cf.se,
        "ci_low": sh_cf.ci_low, "ci_high": sh_cf.ci_high,
        "ci_width": (sh_cf.ci_high - sh_cf.ci_low) if sh_cf.evaluable else np.nan,
        "covered": bool(sh_cf.ci_low <= true_tau <= sh_cf.ci_high) if sh_cf.evaluable else np.nan,
        "sig_call": bool(sh_cf.evaluable and sh_cf.pval < 0.05),
        "raw_slope": sh_cf.raw_slope, "raw_se": sh_cf.raw_se,
        "exposure_sd": sh_cf.exposure_sd, "outcome_sd": sh_cf.outcome_sd,
    })

    # 6. Matched Composition-Adjusted OLS Baseline (single-fit Frisch-Waugh OLS + shifted-block SE)
    at_ols = rs_el - _fit_nuisance_reg(H_ring_closed, rs_el, H_ring_closed, "ols", rep)
    yt_ols = y_el - _fit_nuisance_reg(H_ring_closed, y_el, H_ring_closed, "ols", rep + 100)
    res_ols = _eval_from_residuals(rs_el, y_el, at_ols, yt_ols, xy_el, sid_el, geo["cids_550"], 550.0, "shifted_blocks")
    out.append(_pack_row(world, rep, "Matched_OLS_SameTarget", true_tau, res_ols))

    # 7. Matched Composition-Adjusted Ridge Baseline (single-fit RidgeCV + shifted-block SE)
    at_rdg = rs_el - _fit_nuisance_reg(H_ring_closed, rs_el, H_ring_closed, "cv_ridge", rep)
    yt_rdg = y_el - _fit_nuisance_reg(H_ring_closed, y_el, H_ring_closed, "cv_ridge", rep + 100)
    res_rdg = _eval_from_residuals(rs_el, y_el, at_rdg, yt_rdg, xy_el, sid_el, geo["cids_550"], 550.0, "shifted_blocks")
    out.append(_pack_row(world, rep, "Matched_Ridge_SameTarget", true_tau, res_rdg))

    # 8. Buffered CV-Ridge DML (2D interleaved buffered CV + RidgeCV + shifted-block SE)
    at_br, yt_br = _crossfit_with_plan(rs_el, y_el, H_ring_closed, geo["plan_2d_550"], "cv_ridge", rep)
    res_br = _eval_from_residuals(rs_el, y_el, at_br, yt_br, xy_el, sid_el, geo["cids_550"], 550.0, "shifted_blocks")
    out.append(_pack_row(world, rep, "SpatialCausal_Buffered_CVRidge", true_tau, res_br))

    # 9. Legacy v2.0 Strip Raw-HGBT DML (1D strip buffered CV + unanchored HistGBR + single-grid SE -> reproduces 76.3% W1 diagnosis!)
    at_leg, yt_leg = _crossfit_with_plan(rs_el, y_el, H_ring_closed, geo["plan_strip_550"], "hgbt_raw", rep)
    res_leg = _eval_from_residuals(rs_el, y_el, at_leg, yt_leg, xy_el, sid_el, geo["cids_550"], 550.0, "single_grid")
    out.append(_pack_row(world, rep, "SpatialCausal_Legacy_StripHGBT", true_tau, res_leg))

    # 10. Upgraded SpatialCausal v2.1 Buffered DML (2D interleaved buffered CV + CV-stacked Linear+HGBT + shifted-block SE)
    at_v2, yt_v2 = _crossfit_with_plan(rs_el, y_el, H_ring_closed, geo["plan_2d_550"], "hgbt", rep)
    res_v2 = _eval_from_residuals(rs_el, y_el, at_v2, yt_v2, xy_el, sid_el, geo["cids_550"], 550.0, "shifted_blocks")
    out.append(_pack_row(world, rep, "SpatialCausal_v2_Buffered", true_tau, res_v2))

    # 11. Zero baseline
    out.append({
        "world": world, "rep": rep, "method": "Always_Zero", "true_tau": true_tau,
        "evaluable": True, "est": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "ci_width": 0.0,
        "covered": (true_tau == 0.0), "sig_call": False,
        "raw_slope": 0.0, "raw_se": 0.0, "exposure_sd": rs_sd, "outcome_sd": float(np.std(y_el, ddof=1)),
    })

    # =========================================================================
    # FACTORIAL CALIBRATION CELLS (on W1, W2, W3, W4, W5)
    # =========================================================================
    fact_rows = []
    if world in ("W1_State_Positive", "W2_Sharp_Null_Homophily", "W3_Abundance_Only_No_State", "W4_Lateral_Contact_Bleed", "W5_Collider_Recruitment"):
        # Oracle nuisance residuals
        at_or = rs_el - oracle_m_a
        yt_or = y_el - oracle_m_y
        # 2D buffered raw HGBT (isolates 1D strip vs 2D balanced split for raw HGBT!)
        at_2d_raw, yt_2d_raw = _crossfit_with_plan(rs_el, y_el, H_ring_closed, geo["plan_2d_550"], "hgbt_raw", rep)
        # Random KFold with CV-stacked HGBT (isolates random vs buffered split under same calibrated nuisance!)
        kf_f = KFold(n_splits=4, shuffle=True, random_state=rep)
        at_rnd_stk = np.zeros(n_el); yt_rnd_stk = np.zeros(n_el)
        for fi, (tr, te) in enumerate(kf_f.split(H_ring_closed)):
            at_rnd_stk[te] = rs_el[te] - _fit_nuisance_reg(H_ring_closed[tr], rs_el[tr], H_ring_closed[te], "hgbt", rep + fi)
            yt_rnd_stk[te] = y_el[te] - _fit_nuisance_reg(H_ring_closed[tr], y_el[tr], H_ring_closed[te], "hgbt", rep + 100 + fi)

        factorial_specs = [
            ("Oracle_NoSplit", "Oracle_True_Nuisance", "cell_iid", 550.0, at_or, yt_or, geo["cids_550"]),
            ("Oracle_NoSplit", "Oracle_True_Nuisance", "single_grid", 550.0, at_or, yt_or, geo["cids_550"]),
            ("Oracle_NoSplit", "Oracle_True_Nuisance", "shifted_blocks", 550.0, at_or, yt_or, geo["cids_550"]),
            ("Random_Cell_KFold", "Raw_Tree_HGBT", "cell_iid", 550.0, at_u, yt_u, geo["cids_550"]),
            ("Random_Cell_KFold", "Raw_Tree_HGBT", "shifted_blocks", 550.0, at_u, yt_u, geo["cids_550"]),
            ("Random_Cell_KFold", "CV_Stacked_Linear_HGBT", "shifted_blocks", 550.0, at_rnd_stk, yt_rnd_stk, geo["cids_550"]),
            ("Buffered_Strip_1D", "Raw_Tree_HGBT", "single_grid", 550.0, at_leg, yt_leg, geo["cids_550"]),
            ("Buffered_Strip_1D", "Raw_Tree_HGBT", "shifted_blocks", 550.0, at_leg, yt_leg, geo["cids_550"]),
            ("Buffered_Interleaved_2D", "Raw_Tree_HGBT", "single_grid", 550.0, at_2d_raw, yt_2d_raw, geo["cids_550"]),
            ("Buffered_Interleaved_2D", "Raw_Tree_HGBT", "shifted_blocks", 550.0, at_2d_raw, yt_2d_raw, geo["cids_550"]),
            ("Buffered_Interleaved_2D", "CV_Ridge", "single_grid", 550.0, at_br, yt_br, geo["cids_550"]),
            ("Buffered_Interleaved_2D", "CV_Ridge", "shifted_blocks", 550.0, at_br, yt_br, geo["cids_550"]),
            ("Buffered_Interleaved_2D", "CV_Stacked_Linear_HGBT", "cell_iid", 550.0, at_v2, yt_v2, geo["cids_550"]),
            ("Buffered_Interleaved_2D", "CV_Stacked_Linear_HGBT", "single_grid", 550.0, at_v2, yt_v2, geo["cids_550"]),
            ("Buffered_Interleaved_2D", "CV_Stacked_Linear_HGBT", "shifted_blocks", 350.0, at_v2, yt_v2, geo["cids_350"]),
            ("Buffered_Interleaved_2D", "CV_Stacked_Linear_HGBT", "shifted_blocks", 550.0, at_v2, yt_v2, geo["cids_550"]),
            ("Buffered_Interleaved_2D", "CV_Stacked_Linear_HGBT", "shifted_blocks", 750.0, at_v2, yt_v2, geo["cids_750"]),
            ("Single_Fit_NoSplit", "Matched_OLS", "shifted_blocks", 550.0, at_ols, yt_ols, geo["cids_550"]),
            ("Single_Fit_NoSplit", "Matched_RidgeCV", "shifted_blocks", 550.0, at_rdg, yt_rdg, geo["cids_550"]),
        ]
        for sp_mode, nuis_m, se_m, bsz, at_x, yt_x, cids_x in factorial_specs:
            rf = _eval_from_residuals(rs_el, y_el, at_x, yt_x, xy_el, sid_el, cids_x, bsz, se_m)
            fact_rows.append({
                "world": world, "rep": rep, "split_strategy": sp_mode, "nuisance_model": nuis_m,
                "variance_estimator": se_m, "block_size_um": bsz, "true_tau": true_tau,
                "evaluable": rf["evaluable"], "est": rf["est"], "se": rf["se"],
                "ci_width": rf["ci_high"] - rf["ci_low"],
                "covered": bool(rf["ci_low"] <= true_tau <= rf["ci_high"]),
                "sig_call": bool(rf["pval"] < 0.05),
            })

    # =========================================================================
    # W5 COMMON-SCALE VS SUBSET-SCALE DECOMPOSITION
    # =========================================================================
    w5_rows = []
    if world == "W5_Collider_Recruitment":
        true_raw_slope = 0.25 / rs_sd
        # Also evaluate contact-adjusted (collider-conditioning on post-signaling sim_contact!) on ALL receivers
        H_post_collider = np.column_stack([geo["log_area_el"], geo["ring_comp_el"], geo["n_ring_snd_el"], (~contact_free_override).astype(float)])
        at_pc, yt_pc = _crossfit_with_plan(rs_el, y_el, H_post_collider, geo["plan_2d_550"], "hgbt", rep)
        res_pc = _eval_from_residuals(rs_el, y_el, at_pc, yt_pc, xy_el, sid_el, geo["cids_550"], 550.0, "shifted_blocks")

        for pop_label, n_sub, raw_b, raw_s, sub_exp_sd, sub_out_sd in [
            ("All_Eligible_PreIntervention_SpatialCausal", n_el, res_v2["raw_slope"], res_v2["raw_se"], rs_sd, res_v2["out_sd"]),
            ("All_Eligible_Matched_Ridge", n_el, res_rdg["raw_slope"], res_rdg["raw_se"], rs_sd, res_rdg["out_sd"]),
            ("All_Eligible_Conditioning_PostContact_Collider", n_el, res_pc["raw_slope"], res_pc["raw_se"], rs_sd, res_pc["out_sd"]),
            ("Zero_Contact_Restricted_Subset", int(np.sum(cf_m)), sh_cf.raw_slope, sh_cf.raw_se, sh_cf.exposure_sd, sh_cf.outcome_sd),
        ]:
            w5_rows.append({
                "rep": rep,
                "specification": pop_label,
                "n_receivers": n_sub,
                "full_cohort_exposure_sd": rs_sd,
                "subset_exposure_sd": sub_exp_sd,
                "exposure_sd_ratio_subset_over_full": sub_exp_sd / rs_sd,
                "subset_outcome_sd": sub_out_sd,
                "true_raw_slope": true_raw_slope,
                "raw_slope": raw_b,
                "raw_se": raw_s,
                "true_common_1sd_tau": 0.25,
                "common_full_sd_slope": raw_b * rs_sd,
                "common_full_sd_se": raw_s * rs_sd,
                "within_subset_sd_slope": raw_b * sub_exp_sd,
                "within_subset_sd_se": raw_s * sub_exp_sd,
            })

    return out, fact_rows, w5_rows


def summarize_table(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, observed=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        n_reps = len(g)
        ev = g[g["evaluable"].astype(bool)]
        n_ev = len(ev)
        tau = float(g["true_tau"].iloc[0])
        rec["n_reps"] = n_reps
        rec["n_evaluable"] = n_ev
        rec["frac_evaluable"] = n_ev / max(n_reps, 1)
        rec["abstention_rate"] = 1.0 - (n_ev / max(n_reps, 1))
        rec["true_tau"] = tau
        if n_ev > 0:
            ests = ev["est"].to_numpy(dtype=float)
            ses = ev["se"].to_numpy(dtype=float)
            rec["mean_est"] = float(np.mean(ests))
            rec["bias"] = float(np.mean(ests) - tau)
            rec["emp_sd"] = float(np.std(ests, ddof=1)) if n_ev > 1 else np.nan
            rec["mean_se"] = float(np.mean(ses))
            rec["se_to_sd_ratio"] = rec["mean_se"] / max(rec["emp_sd"], 1e-12) if n_ev > 1 else np.nan
            rec["rmse"] = float(np.sqrt(np.mean((ests - tau) ** 2)))
            rec["mean_ci_width"] = float(np.mean(ev["ci_width"].to_numpy(dtype=float)))
            rec["coverage_95"] = float(np.mean(ev["covered"].to_numpy(dtype=float)))
            rec["conditional_call_rate"] = float(np.mean(ev["sig_call"].to_numpy(dtype=float)))
        else:
            for k_na in ("mean_est", "bias", "emp_sd", "mean_se", "se_to_sd_ratio", "rmse", "mean_ci_width", "coverage_95", "conditional_call_rate"):
                rec[k_na] = np.nan
        rec["positive_or_false_call_rate"] = float(np.mean(g["sig_call"].to_numpy(dtype=float)))
        rows.append(rec)
    return pd.DataFrame(rows)


def run_spatial_range_grid(geo, n_reps_grid: int = 200) -> pd.DataFrame:
    """Locked spatial-range grid l in {30, 60, 150, 300} um under Homophily Null (tau=0) & Positive State (tau=0.25)."""
    xy_all = geo["xy_all"]
    n_all = len(xy_all)
    elig_idx = geo["elig_idx"]
    n_el = len(elig_idx)
    xy_el = geo["xy_el"]
    sid_el = geo["sid_el"]
    pi_t_el = geo["ring_comp_el"][:, geo["s_col"]]
    pi_norm = (pi_t_el - np.mean(pi_t_el)) / np.std(pi_t_el, ddof=1)

    grid_rows = []
    for l_um in (30.0, 60.0, 150.0, 300.0):
        for tau in (0.0, 0.25):
            for rep in range(n_reps_grid):
                rng = np.random.default_rng(700_000 + int(l_um) * 1000 + int(tau * 100) * 10 + rep)
                U_f = sample_spatial_gp_rff(xy_all, l_um, rng)
                U_y = sample_spatial_gp_rff(xy_el, l_um, rng)  # independent spatial outcome field at scale l_um
                eps = rng.normal(0.0, 0.70, size=n_el)
                Z_s = 0.65 * U_f + rng.normal(0.0, 0.75, size=n_all)
                rs_el = geo["M_ring"] @ Z_s
                cs_el = geo["M_cont"] @ Z_s
                rs_sd = float(np.std(rs_el, ddof=1))
                rs_norm = (rs_el - np.mean(rs_el)) / rs_sd
                y_el = tau * rs_norm + 0.40 * pi_norm + 0.25 * geo["log_area_el"] + 0.60 * U_y + eps
                H = np.column_stack([geo["log_area_el"], geo["ring_comp_el"], geo["n_ring_snd_el"], geo["n_cont_snd_el"], cs_el])

                at_r = rs_el - _fit_nuisance_reg(H, rs_el, H, "cv_ridge", rep)
                yt_r = y_el - _fit_nuisance_reg(H, y_el, H, "cv_ridge", rep + 100)
                at_b, yt_b = _crossfit_with_plan(rs_el, y_el, H, geo["plan_2d_550"], "cv_ridge", rep)

                for m_lbl, at_x, yt_x, se_m, bsz, cids_x in [
                    ("Matched_Ridge_Shifted550", at_r, yt_r, "shifted_blocks", 550.0, geo["cids_550"]),
                    ("Buffered_DML_CellIID", at_b, yt_b, "cell_iid", 550.0, geo["cids_550"]),
                    ("Buffered_DML_Shifted550", at_b, yt_b, "shifted_blocks", 550.0, geo["cids_550"]),
                    ("Buffered_DML_Shifted750", at_b, yt_b, "shifted_blocks", 750.0, geo["cids_750"]),
                ]:
                    rf = _eval_from_residuals(rs_el, y_el, at_x, yt_x, xy_el, sid_el, cids_x, bsz, se_m)
                    grid_rows.append({
                        "length_scale_um": l_um, "true_tau": tau, "method": m_lbl, "rep": rep,
                        "evaluable": rf["evaluable"], "est": rf["est"], "se": rf["se"],
                        "ci_width": rf["ci_high"] - rf["ci_low"],
                        "covered": bool(rf["ci_low"] <= tau <= rf["ci_high"]),
                        "sig_call": bool(rf["pval"] < 0.05),
                    })
    return summarize_table(pd.DataFrame(grid_rows), ["length_scale_um", "true_tau", "method"])


def main():
    t0 = time.time()
    # Preserve original 80-replicate v2.0 tables before overwriting
    for fn in ("simulation_8worlds_summary.csv", "simulation_8worlds_replicates.csv"):
        src = OUT_DIR / fn
        bak = OUT_DIR / fn.replace(".csv", "_v20_80rep_original.csv")
        if src.exists() and not bak.exists():
            shutil.copy2(src, bak)

    geo = build_geometry_fixture()
    print(f"Built held-out real tissue geometry fixture: {len(geo['xy_all']):,} cells, {len(geo['elig_idx']):,} eligible receivers.", flush=True)

    worlds = [
        "W1_State_Positive",
        "W2_Sharp_Null_Homophily",
        "W3_Abundance_Only_No_State",
        "W4_Lateral_Contact_Bleed",
        "W5_Collider_Recruitment",
        "W6_Weak_Surrogate_Null",
        "W7_Strong_Surrogate_Pos",
        "W8_P12_MicroNiche_Ceiling",
    ]
    n_reps = 250
    tasks = [(w, r) for w in worlds for r in range(n_reps)]

    all_rows, fact_rows, w5_rows = [], [], []
    with ProcessPoolExecutor(max_workers=10, initializer=_init_worker, initargs=(geo,)) as ex:
        for r_main, r_fact, r_w5 in ex.map(run_one_replicate, tasks, chunksize=8):
            all_rows.extend(r_main)
            fact_rows.extend(r_fact)
            w5_rows.extend(r_w5)

    df_rep = pd.DataFrame(all_rows)
    df_rep.to_csv(OUT_DIR / "simulation_8worlds_replicates.csv", index=False)

    summary = summarize_table(df_rep, ["world", "method"])
    summary.to_csv(OUT_DIR / "simulation_8worlds_summary.csv", index=False)

    df_fact_rep = pd.DataFrame(fact_rows)
    fact_summary = summarize_table(df_fact_rep, ["world", "split_strategy", "nuisance_model", "variance_estimator", "block_size_um"])
    fact_summary.to_csv(OUT_DIR / "factorial_calibration_benchmark.csv", index=False)

    df_w5 = pd.DataFrame(w5_rows)
    df_w5.to_csv(OUT_DIR / "w5_common_scale_replicates.csv", index=False)
    w5_sum = df_w5.groupby("specification", observed=False).agg(
        n_reps=("rep", "count"),
        mean_n_receivers=("n_receivers", "mean"),
        mean_full_exp_sd=("full_cohort_exposure_sd", "mean"),
        mean_subset_exp_sd=("subset_exposure_sd", "mean"),
        mean_exp_sd_ratio=("exposure_sd_ratio_subset_over_full", "mean"),
        mean_subset_out_sd=("subset_outcome_sd", "mean"),
        true_raw_slope=("true_raw_slope", "mean"),
        mean_raw_slope=("raw_slope", "mean"),
        emp_sd_raw_slope=("raw_slope", "std"),
        true_common_1sd_tau=("true_common_1sd_tau", "first"),
        mean_common_full_sd_slope=("common_full_sd_slope", "mean"),
        emp_sd_common_full_sd_slope=("common_full_sd_slope", "std"),
        mean_common_full_sd_se=("common_full_sd_se", "mean"),
        mean_within_subset_sd_slope=("within_subset_sd_slope", "mean"),
        emp_sd_within_subset_sd_slope=("within_subset_sd_slope", "std"),
    ).reset_index()
    w5_sum["raw_or_common_collider_bias"] = w5_sum["mean_common_full_sd_slope"] - w5_sum["true_common_1sd_tau"]
    w5_sum["raw_or_common_attenuation_pct"] = (1.0 - w5_sum["mean_common_full_sd_slope"] / w5_sum["true_common_1sd_tau"]) * 100.0
    w5_sum["within_subset_apparent_attenuation_pct"] = (1.0 - w5_sum["mean_within_subset_sd_slope"] / w5_sum["true_common_1sd_tau"]) * 100.0
    w5_sum.to_csv(OUT_DIR / "w5_common_scale_decomposition.csv", index=False)

    print("Running locked spatial correlation-range grid...", flush=True)
    range_sum = run_spatial_range_grid(geo, n_reps_grid=200)
    range_sum.to_csv(OUT_DIR / "spatial_range_calibration_grid.csv", index=False)

    print(f"\n=== 8-WORLD SIMULATION BENCHMARK SUMMARY ({n_reps} reps/world = {len(tasks)} experiments in {time.time()-t0:.1f}s) ===", flush=True)
    cols_p = ["world", "method", "frac_evaluable", "true_tau", "mean_est", "bias", "emp_sd", "mean_se", "rmse", "coverage_95", "positive_or_false_call_rate"]
    print(summary[cols_p].round(4).to_string(index=False), flush=True)
    print("\n=== W1 FACTORIAL CALIBRATION BREAKDOWN ===", flush=True)
    print(fact_summary[fact_summary["world"] == "W1_State_Positive"][["split_strategy", "nuisance_model", "variance_estimator", "block_size_um", "bias", "emp_sd", "mean_se", "se_to_sd_ratio", "coverage_95"]].round(4).to_string(index=False), flush=True)
    print("\n=== W5 COMMON-SCALE VS SUBSET-SCALE ACCOUNTING ===", flush=True)
    print(w5_sum[["specification", "mean_n_receivers", "mean_exp_sd_ratio", "true_raw_slope", "mean_raw_slope", "mean_common_full_sd_slope", "mean_within_subset_sd_slope", "raw_or_common_attenuation_pct", "within_subset_apparent_attenuation_pct"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
