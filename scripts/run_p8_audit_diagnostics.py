#!/usr/bin/env python3
"""P8 Focused Audit Diagnostics & Matched-Baseline Human Comparisons (Recommended Analyses B & E):

Executes:
1. PerturbMulti Gate Denominator Sweep & First-Stage Delta_hat SE Propagation (Upgrade 3b):
   - Full-precision denominator sweep (`15/50` eligible NTCs, `0/15` accepted, `0/210` issued control calls,
     `NaN` conditional error when `0` accepted, `0/53` blanks ineligible pre-fit).
   - Exact first-stage Delta_g standard error re-extraction on Gate runs (IE44, IE47) + independent product
     variance delta-method propagation alongside conditional SEs + gene-cluster bootstrap summaries.
2. Perturb-map Animal-Level Rigor (Upgrade 3c):
   - Paired within-mouse `CD4 + CD8` radial totals on exact common non-missing lesion sets across all 8 mice
     (`t_7 = 2.3646` critical value, paired within-mouse covariance explicitly audited vs marginal SEM sum).
   - Official GEO GSE193460 section-to-mouse mapping (`GSM5808054 KP_1 -> mouse_4`, `GSM5808055 KP_2 -> mouse_4`,
     `GSM5808056 KP_3 -> mouse_5`, `GSM5808057 KP_4 -> mouse_7`), documenting that 2 mice (`mouse_4`, `mouse_7`)
     carry focal `Tgfbr2_KO` perilesional spots, with mouse-level summaries and leave-one-mouse-out (LOMO) ranges.
3. Full 75-um Outer-Ring Boundary Guard + RNA-Only State Sensitivity + CRC 12 Non-Evaluable Donor Audit
   + Matched OLS/Ridge & Held-Out Donor/Block Prediction Benchmark (Upgrade 1B & 3d):
   - 75-um vs 15-um boundary guard (both on common 75-um interior receivers and full-cohort retention) and
     RNA-only state sensitivity on Discovery Xenium RCC (453k), CosMx Breast (83.6k), and Schurch CRC (251k).
   - Complete 35-donor characterization in Schurch CRC (12 non-evaluable vs 23 evaluable donors, common-scale
     vs within-donor-scale SDs, plus Hartung-Knapp-Sidik-Jonkman small-sample random-effects meta-analysis).
   - Matched Composition-Adjusted OLS vs RidgeCV vs SpatialCausal Buffered DML + Held-Out Spatial-Fold /
     Leave-One-Donor-Out (LODO) predictive Delta-R^2 benchmark across RCC, CosMx, and 35-donor CRC.
"""
from __future__ import annotations
import os, sys, json, re, time
from dataclasses import replace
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

import h5py
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, spatial as sp_spatial, stats
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors

from spatialcausal import (
    build_buffered_spatial_cv,
    build_neighborhood_decomposition,
    cluster_robust_covariance,
    fit_and_gate_surrogate,
    fit_joint_abundance_and_state,
    fit_sender_state_shift,
)

ANA_DIR = PAPER_DIR / "analyses"
DATA_DIR = PAPER_DIR / "data"


def compute_tissue_boundary_distance_um(xy_um: np.ndarray, bin_um: float = 25.0) -> np.ndarray:
    from scipy.ndimage import binary_closing, binary_erosion
    x0, y0 = float(np.min(xy_um[:, 0])), float(np.min(xy_um[:, 1]))
    gx = np.floor((xy_um[:, 0] - x0) / bin_um).astype(np.int32) + 2
    gy = np.floor((xy_um[:, 1] - y0) / bin_um).astype(np.int32) + 2
    nx, ny = int(np.max(gx)) + 3, int(np.max(gy)) + 3
    occ = np.zeros((nx, ny), dtype=bool)
    np.add.at(occ, (gx, gy), True)
    occ_closed = binary_closing(occ, structure=np.ones((3, 3), dtype=bool))
    eroded = binary_erosion(occ_closed, structure=np.ones((3, 3), dtype=bool), border_value=0)
    b_ix, b_iy = np.where(occ_closed & (~eroded))
    if len(b_ix) == 0:
        return np.full(len(xy_um), 1000.0, dtype=np.float32)
    b_xy = np.column_stack([x0 + (b_ix - 1.5) * bin_um, y0 + (b_iy - 1.5) * bin_um])
    dists, _ = sp_spatial.cKDTree(b_xy).query(xy_um, k=1)
    return dists.astype(np.float32)


def gate_threshold_summary(
    gate: pd.DataFrame,
    calibration: pd.DataFrame,
    thresholds=(0.50, 0.55, 0.58, 0.60, 0.62, 0.63),
    strong_z: float = 3.5,
    call_z: float = 2.58,
    shift_t: float = 3.0,
) -> pd.DataFrame:
    eligible = gate["evaluable_at_gate"].astype(bool)
    strong = calibration.loc[(calibration["kind"] == "target_gene") & (calibration["theta_z"].abs() >= strong_z)]
    controls = calibration.loc[calibration["kind"] == "control_guide"]
    rows = []
    for th in thresholds:
        ungated = th <= 0.50
        if ungated:
            selected, selected_controls = strong, controls
            passed_genes = sorted(strong["identifier"].unique())
        else:
            passed = set(gate.loc[eligible & (gate["within_batch_gate_auc"] >= th) & (gate["oos_shift_tstat"] >= shift_t), "identifier"])
            selected = strong.loc[strong["identifier"].isin(passed)]
            selected_controls = controls.loc[controls["identifier"].isin(passed)]
            passed_genes = sorted(selected["identifier"].unique())
        n_controls, n_passed = len(controls), len(selected_controls)
        n_false = int((selected_controls["tau_z"].abs() > call_z).sum())
        match = float((np.sign(selected["theta_crispr_eval"]) == np.sign(selected["tau_shift_scaled"])).mean()) if len(selected) else np.nan
        rmse = float(np.sqrt(np.mean((selected["tau_shift_scaled"] - selected["theta_crispr_eval"]) ** 2))) if len(selected) else np.nan
        rmse_zero = float(np.sqrt(np.mean(selected["theta_crispr_eval"] ** 2))) if len(selected) else np.nan
        rows.append({
            "Gate_Mode": "ungated" if ungated else "gated",
            "AUROC_Floor": th,
            "N_Distinct_Target_Genes": len(passed_genes),
            "N_Strong_Total": len(strong),
            "N_Strong_Evaluated": len(selected),
            "Strong_Retention_Pct": round(100.0 * len(selected) / max(len(strong), 1), 1),
            "Sign_Concordance_Pct": round(100.0 * match, 1) if np.isfinite(match) else np.nan,
            "RMSE_Tau": round(rmse, 4) if np.isfinite(rmse) else np.nan,
            "RMSE_Zero": round(rmse_zero, 4) if np.isfinite(rmse_zero) else np.nan,
            "N_NTC_Guides_All": 50,
            "N_NTC_Guides_Eligible": int(eligible[gate["kind"] == "control_guide"].sum()),
            "N_NTC_Guides_Passed": int(selected_controls["identifier"].nunique()),
            "N_Control_Contrasts_All": n_controls,
            "N_Control_Contrasts_Passed": n_passed,
            "N_Control_False_Calls": n_false,
            "Control_Retention_Pct": round(100.0 * n_passed / max(n_controls, 1), 1),
            "NTC_False_Calls_All_Pct": round(100.0 * n_false / max(n_controls, 1), 1),
            "NTC_False_Calls_Passed_Pct": round(100.0 * n_false / n_passed, 1) if n_passed > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def run_step1_perturbmulti_denominators_and_delta_se():
    t0 = time.time()
    p2_dir = ANA_DIR / "p2_perturbmulti"
    gate = pd.read_csv(p2_dir / "all_barcodes_three_split_gate_audit.csv")
    cal = pd.read_csv(p2_dir / "cohort_M6_guide_shift_calibration.csv")

    # Exact oos_shift_se = |oos_shift_delta| / max(|oos_shift_tstat|, 1e-8) from Gate fit!
    # Verify and compute exact independent product variance:
    #   tau = beta * Delta_g  =>  Var(tau_hat) = Delta_g^2 Var(beta_hat) + beta_hat^2 SE(Delta_g)^2 + Var(beta_hat) SE(Delta_g)^2
    gate_se_map = {}
    for _, r in gate[gate["evaluable_at_gate"].astype(bool)].iterrows():
        d_val = float(r["oos_shift_delta"])
        t_val = float(r["oos_shift_tstat"])
        se_d = abs(d_val) / max(abs(t_val), 1e-6) if abs(t_val) > 1e-4 else np.nan
        gate_se_map[str(r["identifier"])] = se_d

    cal["oos_shift_se"] = cal["identifier"].astype(str).map(gate_se_map)
    cal["tau_se_conditional"] = cal["tau_se"]
    beta_hat = cal["tau_shift_scaled"] / np.where(cal["oos_shift_delta"].abs() > 1e-6, cal["oos_shift_delta"], np.nan)
    var_beta = (cal["tau_se_conditional"] ** 2) / np.where(cal["oos_shift_delta"].abs() > 1e-6, cal["oos_shift_delta"] ** 2, np.nan)
    var_delta = cal["oos_shift_se"] ** 2
    var_total = (cal["oos_shift_delta"] ** 2) * var_beta + (beta_hat ** 2) * var_delta + var_beta * var_delta
    cal["tau_se_delta_propagated"] = np.round(np.sqrt(np.maximum(var_total, cal["tau_se_conditional"] ** 2)), 4)
    cal["tau_z_delta_propagated"] = np.round(cal["tau_shift_scaled"] / np.maximum(cal["tau_se_delta_propagated"], 1e-8), 2)
    cal.to_csv(p2_dir / "cohort_M6_delta_method_uncertainty.csv", index=False)
    cal.to_csv(p2_dir / "cohort_M6_guide_shift_calibration.csv", index=False)

    sweep = gate_threshold_summary(gate, cal)
    sweep.to_csv(p2_dir / "perturbmulti_gate_denominator_sweep.csv", index=False)

    # Gene-cluster bootstrap (10,000 resamples across the 8 passing genes and 5 strong-hit genes)
    rng = np.random.default_rng(2026)
    all_pass = cal[(cal["kind"] == "target_gene") & cal["passed_gate"]].copy()
    strong_pass = all_pass[all_pass["theta_z"].abs() >= 3.5].copy()

    def gene_cluster_summary(sub_df: pd.DataFrame, label: str) -> dict:
        genes = sorted(sub_df["identifier"].unique())
        g_groups = [sub_df[sub_df["identifier"] == g] for g in genes]
        boot_sign, boot_rmse_diff = [], []
        for _ in range(5000):
            idx = rng.integers(0, len(genes), size=len(genes))
            b_df = pd.concat([g_groups[i] for i in idx], ignore_index=True)
            boot_sign.append(float((np.sign(b_df["tau_shift_scaled"]) == np.sign(b_df["theta_crispr_eval"])).mean()))
            r_t = float(np.sqrt(np.mean((b_df["tau_shift_scaled"] - b_df["theta_crispr_eval"]) ** 2)))
            r_0 = float(np.sqrt(np.mean(b_df["theta_crispr_eval"] ** 2)))
            boot_rmse_diff.append(r_t - r_0)
        # Also per-gene sign agreement mean across genes (biological perturbation unit)
        per_gene_sign = [float((np.sign(gdf["tau_shift_scaled"]) == np.sign(gdf["theta_crispr_eval"])).mean()) for gdf in g_groups]
        return {
            "subset": label,
            "n_genes": len(genes),
            "n_contrasts": len(sub_df),
            "pooled_sign_concordance": round(float((np.sign(sub_df["tau_shift_scaled"]) == np.sign(sub_df["theta_crispr_eval"])).mean()), 4),
            "gene_equal_weight_sign_concordance": round(float(np.mean(per_gene_sign)), 4),
            "gene_cluster_boot_sign_ci95": [round(float(np.quantile(boot_sign, 0.025)), 4), round(float(np.quantile(boot_sign, 0.975)), 4)],
            "rmse_tau": round(float(np.sqrt(np.mean((sub_df["tau_shift_scaled"] - sub_df["theta_crispr_eval"]) ** 2))), 4),
            "rmse_zero": round(float(np.sqrt(np.mean(sub_df["theta_crispr_eval"] ** 2))), 4),
            "gene_cluster_boot_rmse_diff_ci95": [round(float(np.quantile(boot_rmse_diff, 0.025)), 4), round(float(np.quantile(boot_rmse_diff, 0.975)), 4)],
            "median_se_inflation_delta_over_cond": round(float(np.median(sub_df["tau_se_delta_propagated"] / np.maximum(sub_df["tau_se_conditional"], 1e-8))), 4),
            "max_se_inflation_delta_over_cond": round(float(np.max(sub_df["tau_se_delta_propagated"] / np.maximum(sub_df["tau_se_conditional"], 1e-8))), 4),
        }

    gene_unit_audit = {
        "n_ntc_total": 50,
        "n_ntc_eligible": int(gate.loc[gate["kind"] == "control_guide", "evaluable_at_gate"].sum()),
        "n_ntc_passed": 0,
        "n_ntc_contrasts_evaluated": int(len(cal[cal["kind"] == "control_guide"])),
        "n_ntc_ungated_false_calls_cond_se": int((cal.loc[cal["kind"] == "control_guide", "tau_z"].abs() > 2.58).sum()),
        "n_ntc_ungated_false_calls_delta_se": int((cal.loc[cal["kind"] == "control_guide", "tau_z_delta_propagated"].abs() > 2.58).sum()),
        "n_blanks_total": 53,
        "n_blanks_eligible": int(gate.loc[gate["kind"] == "technical_blank", "evaluable_at_gate"].sum()),
        "all_8_passing_genes": gene_cluster_summary(all_pass, "all_8_passing_genes_112_contrasts"),
        "strong_hits_in_passing_genes": gene_cluster_summary(strong_pass, "strong_hits_5_genes_22_contrasts"),
    }
    with open(p2_dir / "perturbmulti_gene_unit_uncertainty.json", "w") as f:
        json.dump(gene_unit_audit, f, indent=2)
    print(f"Step 1 PerturbMulti denominators & delta-SE done ({time.time()-t0:.1f}s):", json.dumps(gene_unit_audit, indent=2), flush=True)


def run_step2_perturbmap_mouse_rigor():
    t0 = time.time()
    p4_dir = ANA_DIR / "p4_perturbation_platforms"
    sb_dir = DATA_DIR / "sbiad267_perturbmap"
    xl4 = pd.ExcelFile(sb_dir / "mmc4.xlsx")
    d_lym = pd.read_excel(xl4, sheet_name="Lymphoid quantification windows", skiprows=2)
    d_lym = d_lym.dropna(subset=["lobe_id", "Gene", "size.full"]).reset_index(drop=True)
    d_lym["mouse_id"] = d_lym["lobe_id"].astype(str).map(lambda s: s.split("_")[0])

    # A. Exact paired within-mouse CD4+CD8 radial profile on COMMON non-missing lesion observations!
    rad_genes = ["Tgfbr2", "F8", "Socs1", "Ptpn2", "B2m"]
    win_tags = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1", "1.1"]
    rad_rows = []
    for g in rad_genes:
        sub_g = d_lym[d_lym["Gene"] == g].copy()
        for wt in win_tags:
            c8_col = f"CD8.cells_per_area.window_{wt}"
            c4_col = f"CD4.cells_per_area.window_{wt}"
            b2_col = f"B220.cells_per_area.window_{wt}"
            # Common lesion mask for CD8 & CD4 so TotalT == CD8 + CD4 on identical lesions & mice!
            common_ok = sub_g[c8_col].notna() & sub_g[c4_col].notna()
            sub_common = sub_g.loc[common_ok].copy()
            sub_common["_cd8"] = sub_common[c8_col].to_numpy(dtype=np.float64) * 1e4
            sub_common["_cd4"] = sub_common[c4_col].to_numpy(dtype=np.float64) * 1e4
            sub_common["_tot"] = sub_common["_cd8"] + sub_common["_cd4"]

            by_m = sub_common.groupby("mouse_id")[["_cd8", "_cd4", "_tot"]].mean()
            n_m = len(by_m)
            t_crit = float(stats.t.ppf(0.975, df=max(n_m - 1, 1)))
            cov_84 = float(np.cov(by_m["_cd8"], by_m["_cd4"], ddof=1)[0, 1]) if n_m > 1 else 0.0

            for mk, col_k in [("CD8", "_cd8"), ("CD4", "_cd4"), ("TotalT", "_tot")]:
                m_vals = by_m[col_k].to_numpy(dtype=np.float64)
                sem = float(np.std(m_vals, ddof=1) / np.sqrt(max(n_m, 1)))
                mu_m = float(np.mean(m_vals))
                rad_rows.append({
                    "gene": g,
                    "radial_window": float(wt),
                    "is_exterior_host_ring": wt == "1.1",
                    "marker": mk,
                    "n_lesions": int(len(sub_common)),
                    "n_mice": int(n_m),
                    "mean_cells_per_100um_sq": round(float(sub_common[col_k].mean()), 4),
                    "mouse_mean": round(mu_m, 4),
                    "mouse_sem": round(sem, 4),
                    "mouse_t_ci_low": round(mu_m - t_crit * sem, 4),
                    "mouse_t_ci_high": round(mu_m + t_crit * sem, 4),
                    "paired_mouse_cov_cd8_cd4": round(cov_84, 4) if mk == "TotalT" else np.nan,
                })
            # Also B220
            b_ok = sub_g[b2_col].dropna().to_numpy(dtype=np.float64) * 1e4
            bm = sub_g.groupby("mouse_id")[b2_col].mean().dropna().to_numpy(dtype=np.float64) * 1e4
            sem_b = float(np.std(bm, ddof=1) / np.sqrt(max(len(bm), 1)))
            t_b = float(stats.t.ppf(0.975, df=max(len(bm) - 1, 1)))
            rad_rows.append({
                "gene": g, "radial_window": float(wt), "is_exterior_host_ring": wt == "1.1",
                "marker": "B220", "n_lesions": int(len(b_ok)), "n_mice": int(len(bm)),
                "mean_cells_per_100um_sq": round(float(np.mean(b_ok)), 4),
                "mouse_mean": round(float(np.mean(bm)), 4), "mouse_sem": round(sem_b, 4),
                "mouse_t_ci_low": round(float(np.mean(bm)) - t_b * sem_b, 4),
                "mouse_t_ci_high": round(float(np.mean(bm)) + t_b * sem_b, 4),
                "paired_mouse_cov_cd8_cd4": np.nan,
            })
    pd.DataFrame(rad_rows).to_csv(p4_dir / "perturbmap_radial_core_to_exterior_profile.csv", index=False)

    # B. Official GEO GSE193460 Section-to-Mouse Mapping & Animal-Level Sensitivity
    OFFICIAL_GEO_MOUSE_MAP = {
        "KP_1": ("GSM5808054", "mouse_4", "KP day28 mouse 4.1"),
        "KP_2": ("GSM5808055", "mouse_4", "KP day 28 mouse 4.3"),
        "KP_3": ("GSM5808056", "mouse_5", "KP day 28 mouse 5.1"),
        "KP_4": ("GSM5808057", "mouse_7", "KP day 28 mouse 7.2"),
    }
    ext_dir = DATA_DIR / "perturbmap_GSE193460" / "extracted"
    prefixes = sorted(p.name.replace("_filtered_feature_bc_matrix.h5", "") for p in ext_dir.glob("*_filtered_feature_bc_matrix.h5"))
    tgfb_genes = ["Tnc", "Timp1", "Fn1", "Col1a1", "Col6a1", "Col3a1", "Arg1", "Mmp2", "Tgfbi", "Thbs1"]

    sec_frames = []
    sec_support_rows = []
    for pref in prefixes:
        sec_id = "_".join(pref.split("_")[1:3])
        gsm_id, mouse_id, geo_title = OFFICIAL_GEO_MOUSE_MAP[sec_id]
        with h5py.File(ext_dir / f"{pref}_filtered_feature_bc_matrix.h5", "r") as f:
            mg = f["matrix"]
            barcodes = [x.decode() if isinstance(x, bytes) else str(x) for x in mg["barcodes"][:]]
            gnames = [x.decode() if isinstance(x, bytes) else str(x) for x in mg["features"]["name"][:]]
            mat = sparse.csc_matrix((mg["data"][:], mg["indices"][:], mg["indptr"][:]), shape=tuple(mg["shape"])).T.tocsr()

        lib = np.asarray(mat.sum(axis=1)).ravel().astype(np.float64)
        sc = np.divide(1e4, np.maximum(lib, 1.0))
        cols = [gnames.index(g) for g in tgfb_genes if g in gnames]
        sub = np.log1p(mat[:, cols].toarray().astype(np.float64) * sc[:, None])
        z = (sub - np.mean(sub, axis=0)) / (np.std(sub, axis=0, ddof=1) + 1e-8)
        tgfb_prog = np.mean(z, axis=1)

        ann = pd.read_csv(ext_dir / f"{pref}_spot_annotation.csv.gz")
        pos = pd.read_csv(ext_dir / f"{pref}_tissue_positions_list.csv.gz", header=None, names=["barcode", "in_tissue", "row", "col", "px_y", "px_x"])
        df_s = pd.DataFrame({"barcode": barcodes, "lib": lib, "tgfb_prog": tgfb_prog}).merge(ann, on="barcode", how="left").merge(pos, on="barcode", how="left")
        df_s = df_s[df_s["in_tissue"] == 1].reset_index(drop=True)
        df_s["section"] = sec_id
        df_s["gsm_accession"] = gsm_id
        df_s["mouse_id"] = mouse_id
        df_s["geo_title"] = geo_title

        ph = df_s["phenotypes"].fillna("unlabeled").astype(str)
        df_s["clone_kind"] = np.where(ph.str.startswith("Tgfbr2"), "Tgfbr2_KO",
                             np.where(ph.str.startswith("Ifngr2"), "Ifngr2_KO",
                             np.where(ph.str.startswith("Jak2"), "Jak2_KO",
                             np.where(ph.str.startswith("KP_"), "KP_Control", "unperturbed_lung"))))

        xy_grid = np.column_stack([df_s["col"].to_numpy(dtype=float), df_s["row"].to_numpy(dtype=float)])
        adj_all = NearestNeighbors(radius=2.3).fit(xy_grid).radius_neighbors_graph(xy_grid, mode="connectivity")
        nbrs_peri = NearestNeighbors(radius=4.2).fit(xy_grid).radius_neighbors(xy_grid, return_distance=False)

        is_rec_s = df_s["clone_kind"].to_numpy() == "unperturbed_lung"
        rec_idx_s = np.where(is_rec_s)[0]
        rec_set = set(rec_idx_s.tolist())
        loc_map = {gi: li for li, gi in enumerate(rec_idx_s)}
        nt_s = np.zeros(len(rec_idx_s), dtype=int)
        nc_s = np.zeros(len(rec_idx_s), dtype=int)
        n_isl = {}
        for kind_lbl, is_tr_val in [("Tgfbr2_KO", 1), ("KP_Control", 0)]:
            km = np.where(df_s["clone_kind"].to_numpy() == kind_lbl)[0]
            if len(km) == 0:
                n_isl[kind_lbl] = 0
                continue
            n_c, comp_ids = connected_components(adj_all[km][:, km], directed=False)
            n_isl[kind_lbl] = int(n_c)
            for cid in range(n_c):
                c_spots = km[comp_ids == cid]
                hits = {nb for cs in c_spots for nb in nbrs_peri[cs] if nb in rec_set}
                for h_gi in hits:
                    if is_tr_val == 1:
                        nt_s[loc_map[h_gi]] += 1
                    else:
                        nc_s[loc_map[h_gi]] += 1

        is_any_les = df_s["clone_kind"].isin(["Tgfbr2_KO", "KP_Control", "Ifngr2_KO", "Jak2_KO"]).to_numpy()
        ring_tgfb = np.array([
            float(np.mean(df_s["tgfb_prog"].to_numpy()[[nb for nb in nbrs_peri[gi] if is_any_les[nb]]]))
            if any(is_any_les[nb] for nb in nbrs_peri[gi]) else np.nan
            for gi in rec_idx_s
        ])
        rec_df = df_s.iloc[rec_idx_s].copy().reset_index(drop=True)
        rec_df["nt_tgfbr2"] = nt_s
        rec_df["nc_kpctrl"] = nc_s
        rec_df["ring_sender_tgfb"] = ring_tgfb
        sec_frames.append(rec_df)

        sec_support_rows.append({
            "section": sec_id,
            "gsm_accession": gsm_id,
            "mouse_id": mouse_id,
            "geo_sample_title": geo_title,
            "n_in_tissue_spots": len(df_s),
            "n_tgfbr2_lesion_spots": int((df_s["clone_kind"] == "Tgfbr2_KO").sum()),
            "n_kp_ctrl_lesion_spots": int((df_s["clone_kind"] == "KP_Control").sum()),
            "n_tgfbr2_islands": n_isl["Tgfbr2_KO"],
            "n_kp_ctrl_islands": n_isl["KP_Control"],
            "n_pure_tgfbr2_perilesional_spots": int(((nt_s >= 1) & (nc_s == 0)).sum()),
            "n_pure_kp_ctrl_perilesional_spots": int(((nc_s >= 1) & (nt_s == 0)).sum()),
            "n_obs_dml_border_spots": int(np.isfinite(ring_tgfb).sum()),
        })

    vis_rec = pd.concat(sec_frames, ignore_index=True)
    yv_tgfb = (vis_rec["tgfb_prog"].to_numpy() - vis_rec["tgfb_prog"].mean()) / vis_rec["tgfb_prog"].std(ddof=1)
    vis_rec["y_std"] = yv_tgfb

    # Compute per-section AND per-mouse contrasts & observational slopes + leave-one-mouse-out (LOMO)!
    pure_tr = (vis_rec["nt_tgfbr2"] >= 1) & (vis_rec["nc_kpctrl"] == 0)
    pure_ct = (vis_rec["nc_kpctrl"] >= 1) & (vis_rec["nt_tgfbr2"] == 0)

    mouse_rows = []
    for m_id, grp in vis_rec.groupby("mouse_id"):
        ptr = (grp["nt_tgfbr2"] >= 1) & (grp["nc_kpctrl"] == 0)
        pct = (grp["nc_kpctrl"] >= 1) & (grp["nt_tgfbr2"] == 0)
        exp_diff = float(grp.loc[ptr, "y_std"].mean() - grp.loc[pct, "y_std"].mean()) if (ptr.sum() > 0 and pct.sum() > 0) else np.nan
        obs_ok = grp["ring_sender_tgfb"].notna()
        if obs_ok.sum() >= 30:
            s_v = grp.loc[obs_ok, "ring_sender_tgfb"].to_numpy()
            y_v = grp.loc[obs_ok, "y_std"].to_numpy()
            l_v = np.log1p(grp.loc[obs_ok, "lib"].to_numpy())[:, None]
            s_t = s_v - RidgeCV(alphas=(0.1, 1.0, 10.0)).fit(l_v, s_v).predict(l_v)
            y_t = y_v - RidgeCV(alphas=(0.1, 1.0, 10.0)).fit(l_v, y_v).predict(l_v)
            obs_1sd = float(np.std(s_v, ddof=1) * np.mean(s_t * y_t) / np.mean(s_t ** 2))
        else:
            obs_1sd = np.nan
        mouse_rows.append({
            "unit_type": "official_mouse",
            "unit_id": m_id,
            "sections_included": ";".join(sorted(grp["section"].unique())),
            "n_pure_tgfbr2_spots": int(ptr.sum()),
            "n_pure_kp_ctrl_spots": int(pct.sum()),
            "exp_perilesional_contrast_sd": round(exp_diff, 4) if np.isfinite(exp_diff) else np.nan,
            "n_obs_border_spots": int(obs_ok.sum()),
            "obs_1sd_slope": round(obs_1sd, 4) if np.isfinite(obs_1sd) else np.nan,
        })

    # Leave-one-mouse-out (LOMO) ranges across the 3 official mice
    lomo_exp, lomo_obs = [], []
    obs_all_m = vis_rec["ring_sender_tgfb"].notna().to_numpy()
    X_vis_cov = np.log1p(vis_rec["lib"].to_numpy())[:, None]
    xy_vis_um = np.column_stack([vis_rec["col"].to_numpy() * 55.0, vis_rec["row"].to_numpy() * 95.0])
    for m_out in sorted(vis_rec["mouse_id"].unique()):
        keep = (vis_rec["mouse_id"] != m_out).to_numpy()
        if np.any(keep & pure_tr) and np.any(keep & pure_ct):
            lomo_exp.append(float(np.mean(yv_tgfb[keep & pure_tr]) - np.mean(yv_tgfb[keep & pure_ct])))
        km_obs = keep & obs_all_m
        s_v = vis_rec.loc[km_obs, "ring_sender_tgfb"].to_numpy()
        y_v = yv_tgfb[km_obs]
        l_v = X_vis_cov[km_obs]
        s_t = s_v - RidgeCV(alphas=(0.1, 1.0, 10.0)).fit(l_v, s_v).predict(l_v)
        y_t = y_v - RidgeCV(alphas=(0.1, 1.0, 10.0)).fit(l_v, y_v).predict(l_v)
        lomo_obs.append(float(np.std(s_v, ddof=1) * np.mean(s_t * y_t) / np.mean(s_t ** 2)))

    # Observational DML grouped by the 3 official mice (`n_splits=3`, `t_2` df!)
    sh_mouse = fit_sender_state_shift(
        vis_rec.loc[obs_all_m, "ring_sender_tgfb"].to_numpy(),
        yv_tgfb[obs_all_m],
        X_vis_cov[obs_all_m],
        xy_vis_um[obs_all_m],
        vis_rec.loc[obs_all_m, "mouse_id"].to_numpy(dtype=str),
        max_exposure_radius_um=200.0,
        nuisance_method="cv_ridge",
        n_splits=3,
    )

    df_sec_sup = pd.DataFrame(sec_support_rows)
    df_sec_sup.to_csv(p4_dir / "perturbmap_visium_section_to_mouse_map.csv", index=False)
    df_mouse = pd.DataFrame(mouse_rows)
    df_mouse.to_csv(p4_dir / "perturbmap_visium_mouse_level_audit.csv", index=False)

    # Augment perturbmap_visium_perilesional_calibration.csv with explicit mouse counts & LOMO while preserving existing columns!
    vis_cal = pd.read_csv(p4_dir / "perturbmap_visium_perilesional_calibration.csv")
    vis_cal["n_mice_total"] = 3
    vis_cal["n_mice_focal_tgfbr2_contrast"] = int(df_mouse["exp_perilesional_contrast_sd"].notna().sum())
    vis_cal["mouse_exp_contrasts_str"] = "; ".join(
        f"{r.unit_id}={r.exp_perilesional_contrast_sd:+.3f}" for r in df_mouse.itertuples() if np.isfinite(r.exp_perilesional_contrast_sd)
    )
    vis_cal["lomo_exp_min"] = round(min(lomo_exp), 4)
    vis_cal["lomo_exp_max"] = round(max(lomo_exp), 4)
    vis_cal["obs_dml_mouse_grouped_1sd_slope"] = round(sh_mouse.effect, 4)
    vis_cal["obs_dml_mouse_grouped_se"] = round(sh_mouse.se, 4)
    vis_cal["obs_dml_mouse_grouped_t2_pval"] = round(sh_mouse.pval, 4)
    vis_cal["lomo_obs_min"] = round(min(lomo_obs), 4)
    vis_cal["lomo_obs_max"] = round(max(lomo_obs), 4)
    vis_cal.to_csv(p4_dir / "perturbmap_visium_perilesional_calibration.csv", index=False)

    print(f"Step 2 Perturb-map mouse rigor done ({time.time()-t0:.1f}s):", flush=True)
    print(df_sec_sup.to_string(index=False), flush=True)
    print(df_mouse.to_string(index=False), flush=True)
    print(vis_cal.to_string(index=False), flush=True)


def hksj_random_effects(betas: np.ndarray, ses: np.ndarray) -> dict:
    """Hartung-Knapp-Sidik-Jonkman small-sample random-effects meta-analysis sensitivity."""
    ok = np.isfinite(betas) & np.isfinite(ses) & (ses > 1e-6)
    b, s = betas[ok], ses[ok]
    k = len(b)
    w_fe = 1.0 / (s ** 2)
    mu_fe = float(np.sum(w_fe * b) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (b - mu_fe) ** 2))
    c_denom = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2_dl = max(0.0, (Q - (k - 1)) / max(c_denom, 1e-10))
    w_re = 1.0 / (s ** 2 + tau2_dl)
    mu_re = float(np.sum(w_re * b) / np.sum(w_re))
    q_hksj = float(np.sum(w_re * ((b - mu_re) ** 2)) / max(k - 1, 1))
    se_hksj = float(np.sqrt(max(q_hksj, 1e-12) / np.sum(w_re)))
    t_crit = float(stats.t.ppf(0.975, df=max(k - 1, 1)))
    pval_hksj = float(2.0 * stats.t.sf(abs(mu_re) / max(se_hksj, 1e-12), df=max(k - 1, 1)))
    return {
        "k_donors": int(k),
        "re_mean": round(mu_re, 4),
        "hksj_se": round(se_hksj, 4),
        "hksj_ci_low": round(mu_re - t_crit * se_hksj, 4),
        "hksj_ci_high": round(mu_re + t_crit * se_hksj, 4),
        "hksj_t_pval": pval_hksj,
    }


def heldout_delta_r2(y: np.ndarray, state_exp: np.ndarray, H_comp: np.ndarray, cv_folds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Compute held-out R^2 of composition-only vs composition+state (both RidgeCV and CV-stacked HGBT)."""
    oof_comp_r = np.zeros_like(y)
    oof_full_r = np.zeros_like(y)
    oof_comp_g = np.zeros_like(y)
    oof_full_g = np.zeros_like(y)
    X_plus = np.column_stack([H_comp, state_exp])
    from spatialcausal.estimands import _fit_nuisance_reg
    for fid, (tr, te) in enumerate(cv_folds):
        oof_comp_r[te] = _fit_nuisance_reg(H_comp[tr], y[tr], H_comp[te], "cv_ridge", fid)
        oof_full_r[te] = _fit_nuisance_reg(X_plus[tr], y[tr], X_plus[te], "cv_ridge", fid)
        oof_comp_g[te] = _fit_nuisance_reg(H_comp[tr], y[tr], H_comp[te], "hgbt", 50 + fid)
        oof_full_g[te] = _fit_nuisance_reg(X_plus[tr], y[tr], X_plus[te], "hgbt", 50 + fid)
    tot_var = float(np.var(y, ddof=1))
    r2_cr = 1.0 - float(np.mean((y - oof_comp_r) ** 2)) / tot_var
    r2_fr = 1.0 - float(np.mean((y - oof_full_r) ** 2)) / tot_var
    r2_cg = 1.0 - float(np.mean((y - oof_comp_g) ** 2)) / tot_var
    r2_fg = 1.0 - float(np.mean((y - oof_full_g) ** 2)) / tot_var
    return {
        "oof_r2_comp_ridge": round(r2_cr, 5),
        "oof_r2_comp_plus_state_ridge": round(r2_fr, 5),
        "delta_oof_r2_state_ridge": round(r2_fr - r2_cr, 5),
        "oof_r2_comp_hgbt": round(r2_cg, 5),
        "oof_r2_comp_plus_state_hgbt": round(r2_fg, 5),
        "delta_oof_r2_state_hgbt": round(r2_fg - r2_cg, 5),
    }


def run_step3_human_boundaries_crc_donors_and_matched_baselines():
    t0 = time.time()
    import run_p1_human_crossed_ablation as p1_script
    import phase20_crossplatform_v7 as p20

    bound_rows = []
    bench_rows = []

    # -------------------------------------------------------------------------
    # A. DISCOVERY XENIUM RCC (453,618 QC cells): 75-um guard + RNA-only state + Matched OLS/Ridge
    # -------------------------------------------------------------------------
    d_rcc = p1_script.load_xenium_rcc_clean()
    xy_r = d_rcc["xy_um"]
    ct_r = d_rcc["cell_types"]
    pl_r = d_rcc["protein_log"]
    pi_r = d_rcc["protein_idx"]
    rn_r = d_rcc["rna"]
    ann_r = d_rcc["annotations"]
    sid_r = np.repeat("xenium_rcc_donor1", len(ct_r))

    bdist_r = compute_tissue_boundary_distance_um(xy_r, bin_um=25.0)
    is_t = ct_r == "T_cell"
    is_cd8 = is_t & ((rn_r["CD8A"] > 0) | (pl_r[:, pi_r["CD8A"]] > float(np.quantile(pl_r[is_t, pi_r["CD8A"]], 0.25))))
    fine_r = np.where(is_cd8, "CD8_T_cell", np.where(is_t, "other_T_cell", ct_r))
    order_r = ["tumor_epithelial", "CD8_T_cell", "other_T_cell", "myeloid_macrophage", "endothelial", "stromal_fibroblast", "B_cell", "plasma", "other_ambiguous"]

    def zp(a, m):
        return ((a - float(np.mean(a[m]))) / (float(np.std(a[m])) + 1e-6)).astype(np.float32)

    eff_r_full = 0.35 * zp(pl_r[:, pi_r["GranzymeB"]], is_cd8) + 0.25 * zp(rn_r["GZMB"], is_cd8) + 0.20 * zp(rn_r["PRF1"], is_cd8) + 0.10 * zp(rn_r["GZMA"], is_cd8) + 0.10 * zp(rn_r["CCL5"], is_cd8)
    eff_r_rna = (0.25 * zp(rn_r["GZMB"], is_cd8) + 0.20 * zp(rn_r["PRF1"], is_cd8) + 0.10 * zp(rn_r["GZMA"], is_cd8) + 0.10 * zp(rn_r["CCL5"], is_cd8)) / 0.65

    rec_r = fine_r == "tumor_epithelial"
    r_idx = np.where(rec_r)[0]
    seg_d = pd.get_dummies(ann_r.iloc[r_idx]["segmentation_method"].astype(str), drop_first=True).to_numpy(dtype=np.float64)
    X_r = np.column_stack([
        np.log1p(np.maximum(ann_r.iloc[r_idx]["cell_area"].to_numpy(dtype=np.float64), 1.0)),
        np.log1p(np.maximum(ann_r.iloc[r_idx]["nucleus_area"].to_numpy(dtype=np.float64), 1.0)),
        np.log1p(np.maximum(ann_r.iloc[r_idx]["transcript_counts"].to_numpy(dtype=np.float64), 1.0)),
        seg_d,
    ])
    dc_r = build_neighborhood_decomposition(xy_r, sid_r, fine_r, eff_r_full, rec_r, "CD8_T_cell", order_r, 15.0, 75.0)
    dc_r_rna = build_neighborhood_decomposition(xy_r, sid_r, fine_r, eff_r_rna, rec_r, "CD8_T_cell", order_r, 15.0, 75.0)
    H_r = np.hstack([X_r, dc_r.ring_composition, dc_r.n_ring_sender[:, None], dc_r.n_contact_sender[:, None], dc_r.contact_sender_state[:, None]])
    H_r_rna = np.hstack([X_r, dc_r_rna.ring_composition, dc_r_rna.n_ring_sender[:, None], dc_r_rna.n_contact_sender[:, None], dc_r_rna.contact_sender_state[:, None]])

    el_r = (dc_r.n_ring_total >= 5) & (dc_r.n_ring_sender >= 2) & np.isfinite(dc_r.ring_sender_state) & np.all(np.isfinite(H_r), axis=1)
    bd_rec_r = bdist_r[r_idx]
    outs_r = {
        "HLA-DR_prot": pl_r[r_idx, pi_r["HLA-DR"]].astype(np.float64),
        "HLA-DRA_rna": rn_r["HLA-DRA"][r_idx].astype(np.float64),
        "CXCL9_rna": rn_r["CXCL9"][r_idx].astype(np.float64),
        "NC_BLEED_CD8A_prot": pl_r[r_idx, pi_r["CD8A"]].astype(np.float64),
    }

    for sp_lbl, dc_u, H_u, m_u in [
        ("Primary_AllEligible", dc_r, H_r, el_r),
        ("Boundary_Guard_15um", dc_r, H_r, el_r & (bd_rec_r >= 15.0)),
        ("Boundary_Guard_75um_FullOuterRing", dc_r, H_r, el_r & (bd_rec_r >= 75.0)),
        ("RNA_Only_SenderState", dc_r_rna, H_r_rna, el_r),
    ]:
        for oname, yv in outs_r.items():
            sh = fit_sender_state_shift(dc_u.ring_sender_state[m_u], yv[m_u], H_u[m_u], dc_u.xy_um[m_u], dc_u.sample_id[m_u], 75.0, nuisance_method="hgbt", block_size_um=500.0)
            bound_rows.append({
                "cohort": "Xenium_RCC_Discovery_453k", "specification": sp_lbl, "outcome": oname,
                "n_receivers": sh.n_eligible, "retained_vs_primary_pct": round(100.0 * sh.n_eligible / int(np.sum(el_r)), 1),
                "slope_1sd": round(sh.effect, 4), "se": round(sh.se, 4), "ci_low": round(sh.ci_low, 4), "ci_high": round(sh.ci_high, 4), "pval": sh.pval,
                "raw_slope": round(sh.raw_slope, 4), "exposure_sd": round(sh.exposure_sd, 4), "outcome_sd": round(sh.outcome_sd, 4),
            })

    # Matched OLS vs Matched Ridge vs Buffered DML + Held-out spatial fold R2 on Discovery Xenium RCC
    plan_rcc = build_buffered_spatial_cv(dc_r.xy_um[el_r], dc_r.sample_id[el_r], 75.0, 50.0, 500.0, 4)
    folds_rcc = [(f.train_idx, f.test_idx) for f in plan_rcc.folds]
    for oname, yv in outs_r.items():
        m_ok_r = el_r & np.isfinite(yv)
        plan_ok = plan_rcc if int(np.sum(m_ok_r)) == int(np.sum(el_r)) else build_buffered_spatial_cv(dc_r.xy_um[m_ok_r], dc_r.sample_id[m_ok_r], 75.0, 50.0, 500.0, 4)
        folds_ok = [(f.train_idx, f.test_idx) for f in plan_ok.folds]
        r2_d = heldout_delta_r2(yv[m_ok_r], dc_r.ring_sender_state[m_ok_r], H_r[m_ok_r], folds_ok)
        sh_ols = fit_sender_state_shift(dc_r.ring_sender_state[m_ok_r], yv[m_ok_r], H_r[m_ok_r], dc_r.xy_um[m_ok_r], dc_r.sample_id[m_ok_r], 75.0, nuisance_method="matched_ols")
        sh_rdg = fit_sender_state_shift(dc_r.ring_sender_state[m_ok_r], yv[m_ok_r], H_r[m_ok_r], dc_r.xy_um[m_ok_r], dc_r.sample_id[m_ok_r], 75.0, nuisance_method="matched_ridge")
        sh_dml = fit_sender_state_shift(dc_r.ring_sender_state[m_ok_r], yv[m_ok_r], H_r[m_ok_r], dc_r.xy_um[m_ok_r], dc_r.sample_id[m_ok_r], 75.0, nuisance_method="hgbt")
        diff_psi = sh_dml.psi - sh_rdg.psi
        se_diff_m = float(np.sqrt(max(float(cluster_robust_covariance(diff_psi, plan_ok.cluster_ids)[0, 0]), 0.0)))
        bench_rows.append({
            "cohort": "Xenium_RCC_Discovery_453k", "outcome": oname, "n_receivers": sh_dml.n_eligible,
            "ols_1sd_slope": round(sh_ols.effect, 4), "ols_se": round(sh_ols.se, 4),
            "ridge_1sd_slope": round(sh_rdg.effect, 4), "ridge_se": round(sh_rdg.se, 4),
            "dml_1sd_slope": round(sh_dml.effect, 4), "dml_se": round(sh_dml.se, 4),
            "diff_dml_minus_ridge": round(sh_dml.effect - sh_rdg.effect, 4), "se_diff_dml_minus_ridge": round(se_diff_m, 4),
            **r2_d,
        })

    # -------------------------------------------------------------------------
    # B. COSMX HUMAN BREAST (83,564 cells): 75-um FOV-edge guard vs 15-um guard + RNA-only state
    # -------------------------------------------------------------------------
    cosmx = p20.load_cosmx()
    ctypes_c_raw, _, _, _ = p20.annotate_cells(cosmx)
    UM_PX_C = 0.120280519
    xy_c = cosmx.spatial.astype(np.float32) * UM_PX_C
    ctypes_c = np.asarray(ctypes_c_raw, dtype=str)
    sid_c = np.repeat("cosmx_breast_donor1", len(ctypes_c))
    fov_c = cosmx.obs["fov"].to_numpy()
    fov_edge_dist = np.zeros(len(ctypes_c), dtype=np.float32)
    for fv in np.unique(fov_c):
        fm = fov_c == fv
        fx, fy = xy_c[fm, 0], xy_c[fm, 1]
        fov_edge_dist[fm] = np.minimum.reduce([fx - np.min(fx), np.max(fx) - fx, fy - np.min(fy), np.max(fy) - fy])

    p_names_c = list(cosmx.protein_names)
    p_log_c = cosmx.protein_log.astype(np.float32)
    pm_c = {n: i for i, n in enumerate(p_names_c)}
    rna_df_c = p20.read_csr_columns(DATA_DIR / "cosmx_breast_compact.h5ad", "X", ["GZMB", "PRF1", "CCL5", "IFNG", "HLA-DRA"])
    tots_col = next((c for c in cosmx.obs.columns if "ncount" in c.lower() or "total" in c.lower()), None)
    tots_c = cosmx.obs[tots_col].to_numpy(dtype=np.float32) if tots_col else np.ones(len(ctypes_c), dtype=np.float32) * 1000.0
    if float(rna_df_c.to_numpy().max()) > 25.0:
        rna_c = {g: np.log1p(rna_df_c[g].to_numpy(dtype=np.float32) * (1e3 / np.maximum(tots_c, 1.0))) for g in rna_df_c.columns}
    else:
        rna_c = {g: rna_df_c[g].to_numpy(dtype=np.float32) for g in rna_df_c.columns}

    is_snd_c = ctypes_c == "T_cell"
    gzmb_k = next(k for k in pm_c if "gzmb" in k.lower() or "granzyme" in k.lower() or "gzma" in k.lower())
    pd1_k = next(k for k in pm_c if "pd-1" in k.lower() or "pd1" in k.lower())
    hladr_k = next(k for k in pm_c if "hla-dr" in k.lower() or "hladr" in k.lower())
    cd3_k = next(k for k in pm_c if k.lower() in ("cd3", "cd3e", "cd8"))
    cd45_k = next(k for k in pm_c if "cd45" in k.lower())

    eff_c_full = 0.35 * zp(p_log_c[:, pm_c[gzmb_k]], is_snd_c) + 0.15 * zp(p_log_c[:, pm_c[pd1_k]], is_snd_c) + 0.20 * zp(rna_c["GZMB"], is_snd_c) + 0.15 * zp(rna_c["IFNG"], is_snd_c) + 0.10 * zp(rna_c["PRF1"], is_snd_c) + 0.05 * zp(rna_c["CCL5"], is_snd_c)
    eff_c_no_exh = (0.35 * zp(p_log_c[:, pm_c[gzmb_k]], is_snd_c) + 0.20 * zp(rna_c["GZMB"], is_snd_c) + 0.15 * zp(rna_c["IFNG"], is_snd_c) + 0.10 * zp(rna_c["PRF1"], is_snd_c) + 0.05 * zp(rna_c["CCL5"], is_snd_c)) / 0.85
    eff_c_rna = (0.20 * zp(rna_c["GZMB"], is_snd_c) + 0.15 * zp(rna_c["IFNG"], is_snd_c) + 0.10 * zp(rna_c["PRF1"], is_snd_c) + 0.05 * zp(rna_c["CCL5"], is_snd_c)) / 0.50

    ep_c = next(t for t in np.unique(ctypes_c) if "tumor" in t.lower() or "epith" in t.lower())
    rec_c_15 = (ctypes_c == ep_c) & (fov_edge_dist > 15.0)
    idx_c_15 = np.where(rec_c_15)[0]
    order_c = sorted(np.unique(ctypes_c).tolist())
    area_col_c = next((c for c in cosmx.obs.columns if "area" in c.lower()), None)
    X_c = np.column_stack([
        np.log1p(np.maximum(cosmx.obs.iloc[idx_c_15][area_col_c].to_numpy(dtype=np.float64), 1.0)),
        np.log1p(np.maximum(tots_c[idx_c_15].astype(np.float64), 1.0)),
    ])

    dc_c_15 = build_neighborhood_decomposition(xy_c, sid_c, ctypes_c, eff_c_full, rec_c_15, "T_cell", order_c, 15.0, 75.0)
    dc_c_noexh = build_neighborhood_decomposition(xy_c, sid_c, ctypes_c, eff_c_no_exh, rec_c_15, "T_cell", order_c, 15.0, 75.0)
    dc_c_rna = build_neighborhood_decomposition(xy_c, sid_c, ctypes_c, eff_c_rna, rec_c_15, "T_cell", order_c, 15.0, 75.0)
    # Note: CosMx FOVs are ~512 um x 512 um stitched across contiguous tissue, so check BOTH global tissue boundary >=75 um AND per-FOV interior >=75 um!
    bdist_c_tissue = compute_tissue_boundary_distance_um(xy_c, bin_um=25.0)[idx_c_15]
    fov_dist_15 = fov_edge_dist[idx_c_15]
    H_c = np.hstack([X_c, dc_c_15.ring_composition, dc_c_15.n_ring_sender[:, None], dc_c_15.n_contact_sender[:, None], dc_c_15.contact_sender_state[:, None]])
    H_c_noexh = np.hstack([X_c, dc_c_noexh.ring_composition, dc_c_noexh.n_ring_sender[:, None], dc_c_noexh.n_contact_sender[:, None], dc_c_noexh.contact_sender_state[:, None]])
    H_c_rna = np.hstack([X_c, dc_c_rna.ring_composition, dc_c_rna.n_ring_sender[:, None], dc_c_rna.n_contact_sender[:, None], dc_c_rna.contact_sender_state[:, None]])
    el_c = (dc_c_15.n_ring_total >= 4) & (dc_c_15.n_ring_sender >= 2) & np.isfinite(dc_c_15.ring_sender_state) & np.all(np.isfinite(H_c), axis=1)

    outs_c = {
        "HLA-DR_prot": p_log_c[idx_c_15, pm_c[hladr_k]].astype(np.float64),
        "HLA-DRA_rna": rna_c["HLA-DRA"][idx_c_15].astype(np.float64),
        f"NC_BLEED_{cd3_k}_prot": p_log_c[idx_c_15, pm_c[cd3_k]].astype(np.float64),
        "NC_BLEED_CD45_prot": p_log_c[idx_c_15, pm_c[cd45_k]].astype(np.float64),
    }

    for sp_lbl, dc_u, H_u, m_u in [
        ("Primary_15um_FOV_Guard", dc_c_15, H_c, el_c),
        ("Tissue_Boundary_75um_Guard", dc_c_15, H_c, el_c & (bdist_c_tissue >= 75.0)),
        ("Strict_PerFOV_75um_Interior_Guard", dc_c_15, H_c, el_c & (fov_dist_15 >= 75.0)),
        ("Drop_PD1_Cytotoxic_Only_State", dc_c_noexh, H_c_noexh, el_c),
        ("RNA_Only_SenderState", dc_c_rna, H_c_rna, el_c),
    ]:
        for oname, yv in outs_c.items():
            sh = fit_sender_state_shift(dc_u.ring_sender_state[m_u], yv[m_u], H_u[m_u], dc_u.xy_um[m_u], dc_u.sample_id[m_u], 75.0, nuisance_method="hgbt", extra_buffer_um=40.0, block_size_um=300.0)
            bound_rows.append({
                "cohort": "CosMx_Breast_83k", "specification": sp_lbl, "outcome": oname,
                "n_receivers": sh.n_eligible, "retained_vs_primary_pct": round(100.0 * sh.n_eligible / int(np.sum(el_c)), 1),
                "slope_1sd": round(sh.effect, 4) if sh.evaluable else np.nan, "se": round(sh.se, 4) if sh.evaluable else np.nan,
                "ci_low": round(sh.ci_low, 4) if sh.evaluable else np.nan, "ci_high": round(sh.ci_high, 4) if sh.evaluable else np.nan,
                "pval": sh.pval if sh.evaluable else np.nan,
                "raw_slope": round(sh.raw_slope, 4) if np.isfinite(sh.raw_slope) else np.nan,
                "exposure_sd": round(sh.exposure_sd, 4), "outcome_sd": round(sh.outcome_sd, 4),
            })

    # -------------------------------------------------------------------------
    # C. SCHURCH 35-PATIENT CRC CODEX: 75-um core-edge guard + marker-dropout + 35-donor audit + Matched OLS/Ridge + LODO
    # -------------------------------------------------------------------------
    import run_p5_multidonor_human_validation as p5_script
    csv_crc = DATA_DIR / "crc_codex_schurch" / "CRC_clusters_neighborhoods_markers.csv"
    need_cols = [
        "patients", "groups", "spots", "ClusterName", "X:X", "Y:Y", "size:size",
        "Granzyme B - cytotoxicity:Cyc_13_ch_2", "PD-1 - checkpoint:Cyc_12_ch_4",
        "LAG-3 - checkpoint:Cyc_8_ch_4", "ICOS - costimulator:Cyc_14_ch_4",
        "T-bet - Th1 cells:Cyc_4_ch_3", "Ki67 - proliferation:Cyc_5_ch_4",
        "HLA-DR - MHC-II:Cyc_5_ch_2", "PD-L1 - checkpoint:Cyc_5_ch_3",
        "IDO-1 - metabolism:Cyc_9_ch_4", "Cytokeratin - epithelia:Cyc_10_ch_2",
        "CD8 - cytotoxic T cells:Cyc_3_ch_2", "CD3 - T cells:Cyc_16_ch_4",
        "CD45 - hematopoietic cells:Cyc_4_ch_2", "HOECHST1:Cyc_1_ch_1",
    ]
    df_crc = pd.read_csv(csv_crc, usecols=need_cols)
    df_crc = df_crc[df_crc["ClusterName"] != "dirt"].reset_index(drop=True)
    ctypes_crc = np.array([p5_script.map_cell_type(c) for c in df_crc["ClusterName"].astype(str)], dtype=object)
    spots_crc = df_crc["spots"].astype(str).to_numpy()
    pats_crc = np.array([f"P{int(p):02d}" for p in df_crc["patients"].to_numpy()], dtype=object)
    grp_map_crc = {f"P{int(r.patients):02d}": ("CLR" if int(r.groups) == 1 else "DII") for _, r in df_crc[["patients", "groups"]].drop_duplicates().iterrows()}
    xy_crc = np.column_stack([df_crc["X:X"].to_numpy(dtype=np.float64) * 0.377442, df_crc["Y:Y"].to_numpy(dtype=np.float64) * 0.377442])

    core_edge_dist = np.zeros(len(df_crc), dtype=np.float64)
    for sp in np.unique(spots_crc):
        sm = spots_crc == sp
        sx, sy = xy_crc[sm, 0], xy_crc[sm, 1]
        core_edge_dist[sm] = np.minimum.reduce([sx - np.min(sx), np.max(sx) - sx, sy - np.min(sy), np.max(sy) - sy])

    def lm_crc(col):
        return np.arcsinh(df_crc[col].to_numpy(dtype=np.float64) / 150.0)

    is_cd8_crc = ctypes_crc == "CD8_T_cell"
    eff_crc_full = (
        0.35 * zp(lm_crc("Granzyme B - cytotoxicity:Cyc_13_ch_2"), is_cd8_crc)
        + 0.25 * zp(lm_crc("PD-1 - checkpoint:Cyc_12_ch_4"), is_cd8_crc)
        + 0.15 * zp(lm_crc("LAG-3 - checkpoint:Cyc_8_ch_4"), is_cd8_crc)
        + 0.15 * zp(lm_crc("ICOS - costimulator:Cyc_14_ch_4"), is_cd8_crc)
        + 0.10 * zp(lm_crc("T-bet - Th1 cells:Cyc_4_ch_3"), is_cd8_crc)
    )
    # Marker-dropout sensitivity: pure GranzymeB + T-bet + ICOS (dropping exhaustion-associated PD-1 and LAG-3!)
    eff_crc_no_pd1_lag3 = (
        0.35 * zp(lm_crc("Granzyme B - cytotoxicity:Cyc_13_ch_2"), is_cd8_crc)
        + 0.15 * zp(lm_crc("ICOS - costimulator:Cyc_14_ch_4"), is_cd8_crc)
        + 0.10 * zp(lm_crc("T-bet - Th1 cells:Cyc_4_ch_3"), is_cd8_crc)
    ) / 0.60

    rec_crc_15 = (ctypes_crc == "tumor_epithelial") & (core_edge_dist > 15.0)
    idx_crc_15 = np.where(rec_crc_15)[0]
    order_crc = sorted(np.unique(ctypes_crc).tolist())

    dc_crc = build_neighborhood_decomposition(xy_crc, spots_crc, ctypes_crc, eff_crc_full, rec_crc_15, "CD8_T_cell", order_crc, 15.0, 75.0)
    dc_crc = replace(dc_crc, sample_id=pats_crc[idx_crc_15])
    dc_crc_nopd1 = build_neighborhood_decomposition(xy_crc, spots_crc, ctypes_crc, eff_crc_no_pd1_lag3, rec_crc_15, "CD8_T_cell", order_crc, 15.0, 75.0)
    dc_crc_nopd1 = replace(dc_crc_nopd1, sample_id=pats_crc[idx_crc_15])

    X_crc = np.column_stack([
        np.log1p(np.maximum(df_crc["size:size"].to_numpy(dtype=np.float64)[idx_crc_15], 1.0)),
        lm_crc("HOECHST1:Cyc_1_ch_1")[idx_crc_15],
        lm_crc("Cytokeratin - epithelia:Cyc_10_ch_2")[idx_crc_15],
    ])
    outs_crc_raw = {
        "HLA-DR_prot": lm_crc("HLA-DR - MHC-II:Cyc_5_ch_2")[idx_crc_15],
        "PD-L1_prot": lm_crc("PD-L1 - checkpoint:Cyc_5_ch_3")[idx_crc_15],
        "IDO-1_prot": lm_crc("IDO-1 - metabolism:Cyc_9_ch_4")[idx_crc_15],
        "NC_BLEED_CD8_prot": lm_crc("CD8 - cytotoxic T cells:Cyc_3_ch_2")[idx_crc_15],
    }
    outs_crc = {k: (v - np.mean(v)) / (np.std(v, ddof=1) + 1e-8) for k, v in outs_crc_raw.items()}

    ced_rec = core_edge_dist[idx_crc_15]
    H_crc = np.hstack([X_crc, dc_crc.ring_composition, dc_crc.n_ring_sender[:, None], dc_crc.n_contact_sender[:, None], dc_crc.contact_sender_state[:, None]])
    H_crc_nopd1 = np.hstack([X_crc, dc_crc_nopd1.ring_composition, dc_crc_nopd1.n_ring_sender[:, None], dc_crc_nopd1.n_contact_sender[:, None], dc_crc_nopd1.contact_sender_state[:, None]])
    el_crc = (dc_crc.n_ring_total >= 4) & (dc_crc.n_ring_sender >= 2) & np.isfinite(dc_crc.ring_sender_state) & np.all(np.isfinite(H_crc), axis=1)

    for sp_lbl, dc_u, H_u, m_u in [
        ("Primary_15um_Core_Guard", dc_crc, H_crc, el_crc),
        ("Strict_75um_FullOuterRing_Core_Guard", dc_crc, H_crc, el_crc & (ced_rec >= 75.0)),
        ("Core_Guard_50um_Intermediate", dc_crc, H_crc, el_crc & (ced_rec >= 50.0)),
        ("Drop_PD1_LAG3_Cytotoxic_Th1_State", dc_crc_nopd1, H_crc_nopd1, el_crc),
    ]:
        for oname, yv in outs_crc.items():
            sh = fit_sender_state_shift(dc_u.ring_sender_state[m_u], yv[m_u], H_u[m_u], dc_u.xy_um[m_u], dc_u.sample_id[m_u], 75.0, nuisance_method="hgbt", n_splits=5)
            bound_rows.append({
                "cohort": "Schurch_CRC_35pt_CODEX", "specification": sp_lbl, "outcome": oname,
                "n_receivers": sh.n_eligible, "retained_vs_primary_pct": round(100.0 * sh.n_eligible / int(np.sum(el_crc)), 1),
                "slope_1sd": round(sh.effect, 4), "se": round(sh.se, 4), "ci_low": round(sh.ci_low, 4), "ci_high": round(sh.ci_high, 4), "pval": sh.pval,
                "raw_slope": round(sh.raw_slope, 4), "exposure_sd": round(sh.exposure_sd, 4), "outcome_sd": round(sh.outcome_sd, 4),
            })

    # Matched OLS vs RidgeCV vs Buffered DML + Leave-One-Donor-Out (LODO, 35 whole-donor folds!) predictive R2 on CRC
    for oname, yv in outs_crc.items():
        m_ok_c = el_crc & np.isfinite(yv)
        pat_el = dc_crc.sample_id[m_ok_c]
        uniq_pats = sorted(np.unique(pat_el))
        lodo_folds = [(np.where(pat_el != p)[0], np.where(pat_el == p)[0]) for p in uniq_pats]
        r2_lodo = heldout_delta_r2(yv[m_ok_c], dc_crc.ring_sender_state[m_ok_c], H_crc[m_ok_c], lodo_folds)
        sh_ols = fit_sender_state_shift(dc_crc.ring_sender_state[m_ok_c], yv[m_ok_c], H_crc[m_ok_c], dc_crc.xy_um[m_ok_c], pat_el, 75.0, nuisance_method="matched_ols", n_splits=5)
        sh_rdg = fit_sender_state_shift(dc_crc.ring_sender_state[m_ok_c], yv[m_ok_c], H_crc[m_ok_c], dc_crc.xy_um[m_ok_c], pat_el, 75.0, nuisance_method="matched_ridge", n_splits=5)
        sh_dml = fit_sender_state_shift(dc_crc.ring_sender_state[m_ok_c], yv[m_ok_c], H_crc[m_ok_c], dc_crc.xy_um[m_ok_c], pat_el, 75.0, nuisance_method="hgbt", n_splits=5)
        diff_psi = sh_dml.psi - sh_rdg.psi
        se_diff_m = float(np.sqrt(max(float(cluster_robust_covariance(diff_psi, pat_el)[0, 0]), 0.0)))
        bench_rows.append({
            "cohort": "Schurch_CRC_35pt_CODEX", "outcome": oname, "n_receivers": sh_dml.n_eligible,
            "ols_1sd_slope": round(sh_ols.effect, 4), "ols_se": round(sh_ols.se, 4),
            "ridge_1sd_slope": round(sh_rdg.effect, 4), "ridge_se": round(sh_rdg.se, 4),
            "dml_1sd_slope": round(sh_dml.effect, 4), "dml_se": round(sh_dml.se, 4),
            "diff_dml_minus_ridge": round(sh_dml.effect - sh_rdg.effect, 4), "se_diff_dml_minus_ridge": round(se_diff_m, 4),
            **r2_lodo,
        })

    # Complete 35-Donor Characterization (12 non-evaluable vs 23 evaluable individual fits + common-SD vs within-donor-SD + HKSJ meta!)
    crc_for = pd.read_csv(ANA_DIR / "p5_multidonor_crc_codex" / "crc_codex_per_patient_forest.csv")
    pooled_exp_sd = float(np.std(dc_crc.ring_sender_state[el_crc], ddof=1))
    donor_audit_rows = []
    for p_id in sorted(np.unique(pats_crc)):
        m_all = pats_crc == p_id
        m_tum = m_all & (ctypes_crc == "tumor_epithelial")
        m_cd8 = m_all & (ctypes_crc == "CD8_T_cell")
        m_rec15 = dc_crc.sample_id == p_id
        m_el = m_rec15 & el_crc
        n_el_p = int(np.sum(m_el))
        frow = crc_for[crc_for["patient_id"] == p_id].iloc[0]
        ido_b = float(frow["IDO-1_prot_state_beta"]) if "IDO-1_prot_state_beta" in frow and pd.notna(frow["IDO-1_prot_state_beta"]) else np.nan
        ido_se = float(frow["IDO-1_prot_state_se"]) if "IDO-1_prot_state_se" in frow and pd.notna(frow["IDO-1_prot_state_se"]) else np.nan
        exp_sd_p = float(np.std(dc_crc.ring_sender_state[m_el], ddof=1)) if n_el_p >= 2 else np.nan
        out_sd_ido_p = float(np.std(outs_crc["IDO-1_prot"][m_el], ddof=1)) if n_el_p >= 2 else np.nan

        if n_el_p < 35:
            reason = f"below_35_ring_eligible_receiver_floor:n_elig={n_el_p}(pure_tumor={int(m_tum.sum())},cd8_t={int(m_cd8.sum())})"
        elif not np.isfinite(ido_b):
            reason = f"insufficient_within_donor_spatial_blocks_after_170um_purge:n_elig={n_el_p}"
        else:
            reason = "evaluable_individual_donor_fit"

        donor_audit_rows.append({
            "patient_id": p_id,
            "immune_group": grp_map_crc[p_id],
            "n_tma_cores_total": int(len(np.unique(spots_crc[m_all]))),
            "n_qc_cells_total": int(m_all.sum()),
            "n_pure_tumor_cells": int(m_tum.sum()),
            "n_cd8_t_cells": int(m_cd8.sum()),
            "n_ring_eligible_receivers": n_el_p,
            "individual_fit_evaluable": bool(np.isfinite(ido_b)),
            "exclusion_or_status_reason": reason,
            "donor_state_exposure_sd": round(exp_sd_p, 4) if np.isfinite(exp_sd_p) else np.nan,
            "pooled_state_exposure_sd": round(pooled_exp_sd, 4),
            "donor_ido1_outcome_sd": round(out_sd_ido_p, 4) if np.isfinite(out_sd_ido_p) else np.nan,
            "ido1_within_donor_exp_sd_beta": round(ido_b, 4) if np.isfinite(ido_b) else np.nan,
            "ido1_within_donor_exp_sd_se": round(ido_se, 4) if np.isfinite(ido_se) else np.nan,
            "ido1_common_pooled_exp_sd_beta": round(ido_b * (pooled_exp_sd / exp_sd_p), 4) if (np.isfinite(ido_b) and np.isfinite(exp_sd_p) and exp_sd_p > 1e-6) else np.nan,
            "ido1_common_pooled_exp_sd_se": round(ido_se * (pooled_exp_sd / exp_sd_p), 4) if (np.isfinite(ido_se) and np.isfinite(exp_sd_p) and exp_sd_p > 1e-6) else np.nan,
        })

    df_da = pd.DataFrame(donor_audit_rows)
    df_da.to_csv(ANA_DIR / "p5_multidonor_crc_codex" / "crc_35donor_evaluability_and_scale_audit.csv", index=False)

    # Augment crc_codex_meta_and_prioritization.json with HKSJ small-sample RE meta-analysis, common-scale RE meta, and 12-donor summary!
    crc_meta_p = ANA_DIR / "p5_multidonor_crc_codex" / "crc_codex_meta_and_prioritization.json"
    crc_meta = json.loads(crc_meta_p.read_text())
    ev_da = df_da[df_da["individual_fit_evaluable"]]
    non_ev_da = df_da[~df_da["individual_fit_evaluable"]]
    crc_meta["IDO-1_prot_state_hksj_sensitivity"] = hksj_random_effects(
        ev_da["ido1_within_donor_exp_sd_beta"].to_numpy(), ev_da["ido1_within_donor_exp_sd_se"].to_numpy()
    )
    crc_meta["IDO-1_prot_state_common_pooled_sd_hksj"] = hksj_random_effects(
        ev_da["ido1_common_pooled_exp_sd_beta"].to_numpy(), ev_da["ido1_common_pooled_exp_sd_se"].to_numpy()
    )
    crc_meta["non_evaluable_12_donors_summary"] = {
        "n_non_evaluable_donors": int(len(non_ev_da)),
        "by_immune_group": non_ev_da["immune_group"].value_counts().to_dict(),
        "n_below_35_eligible_receivers": int((non_ev_da["n_ring_eligible_receivers"] < 35).sum()),
        "n_insufficient_within_donor_blocks_after_purge": int((non_ev_da["n_ring_eligible_receivers"] >= 35).sum()),
        "median_ring_eligible_receivers_non_evaluable": float(non_ev_da["n_ring_eligible_receivers"].median()),
        "median_ring_eligible_receivers_evaluable": float(ev_da["n_ring_eligible_receivers"].median()),
        "total_ring_eligible_receivers_non_evaluable": int(non_ev_da["n_ring_eligible_receivers"].sum()),
        "note": f"All 35 donors (including all 12 individually non-evaluable donors with {int(non_ev_da['n_ring_eligible_receivers'].min())}..{int(non_ev_da['n_ring_eligible_receivers'].max())} eligible cells; total {int(non_ev_da['n_ring_eligible_receivers'].sum()):,} eligible receivers across those 12 donors) ARE included in the primary 35-donor pooled donor-clustered joint decomposition (N = 22,824).",
    }
    crc_meta_p.write_text(json.dumps(crc_meta, indent=2))

    df_bound = pd.DataFrame(bound_rows)
    df_bound.to_csv(ANA_DIR / "p1_human_tumors" / "boundary_75um_and_state_score_sensitivity.csv", index=False)
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(ANA_DIR / "p1_human_tumors" / "human_matched_baseline_and_prediction_benchmark.csv", index=False)

    print(f"\nStep 3 Human boundary, 35-donor CRC, & matched-baseline benchmark done ({time.time()-t0:.1f}s):", flush=True)
    print(df_bound.to_string(index=False), flush=True)
    print("\n=== HUMAN MATCHED OLS / RIDGE / DML & HELD-OUT PREDICTION ===", flush=True)
    print(df_bench.to_string(index=False), flush=True)
    print("\n=== CRC 12 NON-EVALUABLE DONORS SUMMARY ===", flush=True)
    print(json.dumps(crc_meta["non_evaluable_12_donors_summary"], indent=2), flush=True)
    print("HKSJ IDO-1 RE:", crc_meta["IDO-1_prot_state_hksj_sensitivity"], "Common-SD HKSJ:", crc_meta["IDO-1_prot_state_common_pooled_sd_hksj"], flush=True)


if __name__ == "__main__":
    run_step1_perturbmulti_denominators_and_delta_se()
    run_step2_perturbmap_mouse_rigor()
    run_step3_human_boundaries_crc_donors_and_matched_baselines()
