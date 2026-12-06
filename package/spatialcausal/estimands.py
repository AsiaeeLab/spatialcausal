"""SpatialCausal 2.1: Estimands, Orthogonal Decomposition, Overlap Audits, and Matched Baselines.

Implements:
1. Fixed-geometry conditional sender-state shift policy / partial slope (spatially buffered DML + strict trimmed AIPW,
   with zero silent keep-all overlap fallback, CV-stacked linear+nonlinear nuisance learning eliminating tree shrinkage,
   shifted-block spatial HAC covariance, and optional first-stage Delta_hat uncertainty propagation).
2. Matched single-fit composition-adjusted OLS and RidgeCV baselines on identical eligible receivers and adjustment sets.
3. Joint Abundance-vs-State decomposition on identical eligible receivers with full joint cluster covariance.
4. Collider-free ring estimation controlling for 0..r_bleed contact exposure + common-scale exposure/outcome SD accounting.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .spatial_cv import (
    SpatialCVPlan,
    assign_spatial_blocks,
    build_buffered_spatial_cv,
    cluster_robust_covariance,
    shifted_spatial_block_covariance,
)


@dataclass(frozen=True, slots=True)
class NeighborhoodDecomposition:
    """Decomposed neighborhood summaries on an identical receiver index."""
    receiver_idx: np.ndarray
    sample_id: np.ndarray
    xy_um: np.ndarray
    # Ring (r_inner, r_outer] quantities
    n_ring_total: np.ndarray
    n_ring_sender: np.ndarray
    ring_composition: np.ndarray  # (n_rec, K) closed simplex on ring
    ring_sender_state: np.ndarray  # mean Z_j among ring senders (NaN if n_ring_sender == 0)
    ring_total_conflated: np.ndarray  # pi_{i,s} * ring_sender_state (0 if n_ring_sender == 0)
    # Contact (0, r_inner] quantities (for collider-free adjustment & E2b bleed sensitivity)
    n_contact_total: np.ndarray
    n_contact_sender: np.ndarray
    contact_sender_state: np.ndarray  # 0 if no contact sender, else mean state
    type_names: tuple[str, ...]
    sender_type: str
    r_inner_um: float
    r_outer_um: float


@dataclass(frozen=True, slots=True)
class ShiftPolicyResult:
    """Output of spatially buffered partially-linear DML or matched linear/ridge estimator."""
    estimand_name: str
    evaluable: bool
    abstained_reason: str | None
    n_eligible: int
    n_clusters: int
    cv_mode: str
    buffer_um: float
    purged_total: int
    delta_shift: float
    effect: float
    se: float
    ci_low: float
    ci_high: float
    pval: float
    residual_exposure_r2: float
    residual_exposure_sd: float
    psi: np.ndarray
    raw_slope: float = np.nan
    raw_se: float = np.nan
    exposure_sd: float = np.nan
    outcome_sd: float = np.nan


@dataclass(frozen=True, slots=True)
class TrimmedQuantileAIPWResult:
    """Output of strict propensity-trimmed upper-vs-lower quantile contrast (NO keep-all fallback)."""
    estimand_name: str
    evaluable: bool
    abstained_reason: str | None
    n_pre_trim_low: int
    n_pre_trim_high: int
    n_trimmed_low: int
    n_trimmed_high: int
    retained_fraction: float
    kish_ess_low: float
    kish_ess_high: float
    max_ipw_weight: float
    propensity_auc: float
    max_abs_smd_unweighted: float
    max_abs_smd_ipw: float
    n_clusters: int
    cv_mode: str
    effect: float
    se: float
    ci_low: float
    ci_high: float
    pval: float


@dataclass(frozen=True, slots=True)
class JointDecompositionResult:
    """Simultaneous orthogonal decomposition into Conditional Sender State, Reference-Specific Abundance, and Interaction."""
    evaluable: bool
    abstained_reason: str | None
    displaced_reference: str
    n_eligible: int
    n_clusters: int
    cv_mode: str
    beta_state_1sd: float
    se_state_1sd: float
    pval_state: float
    beta_abundance_1sd: float
    se_abundance_1sd: float
    pval_abundance: float
    beta_interaction_1sd: float
    se_interaction_1sd: float
    pval_interaction: float
    diff_state_minus_abundance: float
    se_diff: float
    pval_diff: float
    joint_cov_3x3: np.ndarray


def build_neighborhood_decomposition(
    xy_um: np.ndarray,
    sample_id: np.ndarray,
    cell_types: np.ndarray,
    sender_state_mark: np.ndarray,
    receiver_mask: np.ndarray,
    sender_type: str,
    type_order: Sequence[str],
    r_inner_um: float = 15.0,
    r_outer_um: float = 75.0,
    sender_mask_override: np.ndarray | None = None,
) -> NeighborhoodDecomposition:
    """Extract matched contact (0, r_inner] and outer-ring (r_inner, r_outer] summaries per sample."""
    xy_um = np.asarray(xy_um, dtype=np.float32)
    sample_id = np.asarray(sample_id).astype(str)
    cell_types = np.asarray(cell_types).astype(str)
    sender_state_mark = np.asarray(sender_state_mark, dtype=np.float32)
    receiver_mask = np.asarray(receiver_mask, dtype=bool)
    type_names = tuple(str(t) for t in type_order)
    t_map = {t: i for i, t in enumerate(type_names)}
    tcodes = np.array([t_map.get(t, -1) for t in cell_types], dtype=np.int32)

    if sender_mask_override is not None:
        is_sender = np.asarray(sender_mask_override, dtype=bool)
    else:
        is_sender = cell_types == sender_type

    rec_idx = np.where(receiver_mask)[0]
    n_rec = len(rec_idx)
    K = len(type_names)

    n_ring_total = np.zeros(n_rec, dtype=np.int32)
    n_ring_sender = np.zeros(n_rec, dtype=np.int32)
    ring_comp = np.zeros((n_rec, K), dtype=np.float32)
    ring_state = np.full(n_rec, np.nan, dtype=np.float32)
    ring_conflated = np.zeros(n_rec, dtype=np.float32)

    n_contact_total = np.zeros(n_rec, dtype=np.int32)
    n_contact_sender = np.zeros(n_rec, dtype=np.int32)
    contact_state = np.zeros(n_rec, dtype=np.float32)

    rec_sample = sample_id[rec_idx]
    for s in np.unique(rec_sample):
        s_all = np.where(sample_id == s)[0]
        s_rec_local = np.where(rec_sample == s)[0]
        s_rec_global = rec_idx[s_rec_local]

        nn = NearestNeighbors(algorithm="ball_tree", leaf_size=40).fit(xy_um[s_all])
        dists, neighs = nn.radius_neighbors(xy_um[s_rec_global], radius=float(r_outer_um), return_distance=True)

        s_tc = tcodes[s_all]
        s_is_snd = is_sender[s_all]
        s_mark = sender_state_mark[s_all]

        for k_loc, (arr, d) in enumerate(zip(neighs, dists)):
            i_out = s_rec_local[k_loc]
            g_self = s_rec_global[k_loc]
            not_self = s_all[arr] != g_self
            arr = arr[not_self]
            d = d[not_self]

            if r_inner_um > 0:
                c_mask = d <= r_inner_um
                c_arr = arr[c_mask]
                n_contact_total[i_out] = len(c_arr)
                if len(c_arr) > 0:
                    cs = c_arr[s_is_snd[c_arr]]
                    n_contact_sender[i_out] = len(cs)
                    if len(cs) > 0:
                        contact_state[i_out] = float(np.nanmean(s_mark[cs]))

            r_mask = (d > r_inner_um) & (d <= r_outer_um)
            r_arr = arr[r_mask]
            valid_mask = s_tc[r_arr] >= 0
            r_arr = r_arr[valid_mask]
            m = len(r_arr)
            n_ring_total[i_out] = m
            if m == 0:
                continue
            valid_tc = s_tc[r_arr]
            ring_comp[i_out] = np.bincount(valid_tc, minlength=K).astype(np.float32) / float(m)
            rs = r_arr[s_is_snd[r_arr]]
            rs_fin = rs[np.isfinite(s_mark[rs])]
            ns = len(rs_fin)
            n_ring_sender[i_out] = ns
            if ns > 0:
                ms = float(np.mean(s_mark[rs_fin]))
                ring_state[i_out] = ms
                ring_conflated[i_out] = float(ns * ms) / float(m)

    return NeighborhoodDecomposition(
        receiver_idx=rec_idx,
        sample_id=rec_sample,
        xy_um=xy_um[rec_idx],
        n_ring_total=n_ring_total,
        n_ring_sender=n_ring_sender,
        ring_composition=ring_comp,
        ring_sender_state=ring_state,
        ring_total_conflated=ring_conflated,
        n_contact_total=n_contact_total,
        n_contact_sender=n_contact_sender,
        contact_sender_state=contact_state,
        type_names=type_names,
        sender_type=sender_type,
        r_inner_um=float(r_inner_um),
        r_outer_um=float(r_outer_um),
    )


def _standardize_pair(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    keep = sd > 1e-10
    if not np.any(keep):
        z = np.zeros((len(X_tr), 1), dtype=np.float64)
        zte = np.zeros((len(X_te), 1), dtype=np.float64)
        return z, zte
    return (X_tr[:, keep] - mu[keep]) / sd[keep], (X_te[:, keep] - mu[keep]) / sd[keep]


def _fit_nuisance_reg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, method: str, seed: int) -> np.ndarray:
    if method == "ols":
        Xtr_s, Xte_s = _standardize_pair(X_tr, X_te)
        return LinearRegression().fit(Xtr_s, y_tr).predict(Xte_s).astype(np.float64)
    if method in ("ridge", "cv_ridge"):
        Xtr_s, Xte_s = _standardize_pair(X_tr, X_te)
        mod = RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0)).fit(Xtr_s, y_tr)
        return mod.predict(Xte_s).astype(np.float64)
    if method == "ridge_fixed10":
        sc = StandardScaler().fit(X_tr)
        mod = Ridge(alpha=10.0).fit(sc.transform(X_tr), y_tr)
        return mod.predict(sc.transform(X_te)).astype(np.float64)
    if method == "hgbt_raw":
        mod = HistGradientBoostingRegressor(
            max_iter=90, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=0.1, random_state=seed
        ).fit(X_tr, y_tr)
        return mod.predict(X_te).astype(np.float64)

    # Default ("hgbt" / "semiparametric_hgbt"): CV-stacked RidgeCV linear anchor + boosted nonlinear residual!
    # Preserves exact linear projection unbiasedness (eliminating tree shrinkage bias when nuisances are linear)
    # while learning nonlinear interactions whenever inner 3-fold CV improves MSE.
    Xtr_s, Xte_s = _standardize_pair(X_tr, X_te)
    lin_full = RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0)).fit(Xtr_s, y_tr)
    pred_lin_te = lin_full.predict(Xte_s).astype(np.float64)
    res_full = y_tr - lin_full.predict(Xtr_s)

    if len(y_tr) < 240:
        return pred_lin_te

    # Inner 3-fold CV inside training fold ONLY (zero test-fold leakage!) to pick optimal tree weight w in [0, 1]
    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
    oof_lin = np.empty_like(y_tr, dtype=np.float64)
    oof_gbr = np.empty_like(y_tr, dtype=np.float64)
    for j_f, (itr, ival) in enumerate(kf.split(Xtr_s)):
        m_l = RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0)).fit(Xtr_s[itr], y_tr[itr])
        oof_lin[ival] = m_l.predict(Xtr_s[ival])
        r_itr = y_tr[itr] - m_l.predict(Xtr_s[itr])
        m_g = HistGradientBoostingRegressor(
            max_iter=60, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, random_state=seed + 17 * j_f,
        ).fit(X_tr[itr], r_itr)
        oof_gbr[ival] = m_g.predict(X_tr[ival])

    err_lin = y_tr - oof_lin
    denom_g = float(np.dot(oof_gbr, oof_gbr))
    w_opt = float(np.clip(np.dot(err_lin, oof_gbr) / max(denom_g, 1e-12), 0.0, 1.0)) if denom_g > 1e-10 else 0.0
    if w_opt < 0.05:
        return pred_lin_te

    gbr_full = HistGradientBoostingRegressor(
        max_iter=60, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, random_state=seed,
    ).fit(X_tr, res_full)
    return (pred_lin_te + w_opt * gbr_full.predict(X_te)).astype(np.float64)


def _compute_se_and_df(
    psi: np.ndarray,
    xy: np.ndarray,
    sid: np.ndarray,
    cluster_ids: np.ndarray,
    se_mode: str,
    block_size_um: float,
) -> tuple[np.ndarray, int]:
    psi_arr = np.asarray(psi, dtype=np.float64)
    if psi_arr.ndim == 1:
        psi_arr = psi_arr[:, None]
    n, p = psi_arr.shape
    if se_mode == "cell_iid":
        centered = psi_arr - np.mean(psi_arr, axis=0, keepdims=True)
        cov = (centered.T @ centered) / float(n * max(n - 1, 1))
        return cov, max(n - 1, 1)
    if se_mode == "single_grid_blocks":
        cov = cluster_robust_covariance(psi_arr, cluster_ids)
        return cov, max(len(np.unique(cluster_ids)) - 1, 1)
    # Default "shifted_blocks": specimen-clustered when >=3 specimens, else 2x2 half-shifted macro-block HAC
    cov, g_eff = shifted_spatial_block_covariance(psi_arr, xy, sid, block_size_um=block_size_um)
    return cov, max(g_eff - 1, 1)


def fit_sender_state_shift(
    exposure: np.ndarray,
    outcome: np.ndarray,
    covariates: np.ndarray,
    xy_um: np.ndarray,
    sample_id: np.ndarray,
    max_exposure_radius_um: float,
    delta_shift: float | None = None,
    delta_shift_se: float = 0.0,
    estimand_name: str = "conditional_sender_state_shift",
    nuisance_method: str = "cv_ridge",
    extra_buffer_um: float = 50.0,
    block_size_um: float = 500.0,
    n_splits: int = 4,
    max_r2_collinearity: float = 0.95,
    partition_mode: str = "interleaved_2d",
    se_mode: str = "shifted_blocks",
    seed: int = 0,
) -> ShiftPolicyResult:
    """Spatially buffered Neyman-orthogonal DML or matched linear/ridge estimator for +delta exposure shift."""
    exp = np.asarray(exposure, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    X = np.asarray(covariates, dtype=np.float64)
    xy = np.asarray(xy_um, dtype=np.float64)
    sid = np.asarray(sample_id).astype(str)

    ok = np.isfinite(exp) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if np.sum(ok) < 150:
        return ShiftPolicyResult(estimand_name, False, f"insufficient_finite_receivers:n={int(np.sum(ok))}", int(np.sum(ok)), 0, "none", 0.0, 0, 0.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.zeros(0))

    exp, y, X, xy, sid = exp[ok], y[ok], X[ok], xy[ok], sid[ok]
    exp_sd = float(np.std(exp, ddof=1))
    out_sd = float(np.std(y, ddof=1))
    delta = exp_sd if delta_shift is None else float(delta_shift)

    # Single-fit matched linear / CV-ridge baselines on identical receivers, covariates, and spatial HAC SE
    if nuisance_method in ("matched_ols", "matched_ridge"):
        base_m = "ols" if nuisance_method == "matched_ols" else "cv_ridge"
        cids_single = assign_spatial_blocks(xy, sid, block_size_um=block_size_um)
        if len(np.unique(sid)) >= 3:
            cids_single = sid
        a_tilde = exp - _fit_nuisance_reg(X, exp, X, base_m, seed)
        y_tilde = y - _fit_nuisance_reg(X, y, X, base_m, seed + 100)
        var_raw = float(np.var(exp, ddof=1))
        var_res = float(np.var(a_tilde, ddof=1))
        r2_in = float(1.0 - var_res / max(var_raw, 1e-12))
        if r2_in >= max_r2_collinearity or var_res < 1e-8:
            return ShiftPolicyResult(
                estimand_name, False, f"exposure_collinear_with_adjustment:R2={r2_in:.4f}>={max_r2_collinearity}",
                len(y), len(np.unique(cids_single)), nuisance_method, 0.0, 0, delta,
                np.nan, np.nan, np.nan, np.nan, np.nan, r2_in, float(np.sqrt(max(var_res, 0.0))), np.zeros(0),
                np.nan, np.nan, exp_sd, out_sd,
            )
        denom = float(np.mean(a_tilde ** 2))
        beta = float(np.mean(a_tilde * y_tilde) / denom)
        psi_beta = a_tilde * (y_tilde - beta * a_tilde) / denom
        cov_b, df = _compute_se_and_df(psi_beta, xy, sid, cids_single, se_mode, block_size_um)
        var_beta = max(float(cov_b[0, 0]), 0.0)
        raw_se = float(np.sqrt(var_beta))
        eff = float(delta * beta)
        d_se = max(float(delta_shift_se), 0.0)
        var_eff = (delta ** 2) * var_beta + (beta ** 2) * (d_se ** 2) + var_beta * (d_se ** 2)
        se = float(np.sqrt(max(var_eff, 0.0)))
        t_crit = float(stats.t.ppf(0.975, df=df))
        pval = float(2.0 * stats.t.sf(abs(eff) / max(se, 1e-12), df=df))
        psi = delta * psi_beta + eff
        return ShiftPolicyResult(
            estimand_name=estimand_name, evaluable=True, abstained_reason=None,
            n_eligible=len(y), n_clusters=df + 1, cv_mode=nuisance_method, buffer_um=0.0, purged_total=0,
            delta_shift=delta, effect=eff, se=se, ci_low=eff - t_crit * se, ci_high=eff + t_crit * se, pval=pval,
            residual_exposure_r2=r2_in, residual_exposure_sd=float(np.sqrt(var_res)), psi=psi,
            raw_slope=beta, raw_se=raw_se, exposure_sd=exp_sd, outcome_sd=out_sd,
        )

    cv_plan = build_buffered_spatial_cv(
        xy, sid, max_exposure_radius_um=max_exposure_radius_um,
        extra_buffer_um=extra_buffer_um, block_size_um=block_size_um,
        n_splits=n_splits, partition_mode=partition_mode,
    )
    if not cv_plan.evaluable:
        return ShiftPolicyResult(estimand_name, False, cv_plan.abstained_reason, len(y), cv_plan.n_clusters, cv_plan.mode, cv_plan.buffer_um, 0, delta, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.zeros(0), np.nan, np.nan, exp_sd, out_sd)

    a_tilde = np.zeros(len(y), dtype=np.float64)
    y_tilde = np.zeros(len(y), dtype=np.float64)
    covered = np.zeros(len(y), dtype=bool)
    purged_tot = 0

    for fold in cv_plan.folds:
        tr, te = fold.train_idx, fold.test_idx
        purged_tot += fold.purged_count
        m_a = _fit_nuisance_reg(X[tr], exp[tr], X[te], nuisance_method, seed + fold.fold_id)
        m_y = _fit_nuisance_reg(X[tr], y[tr], X[te], nuisance_method, seed + 100 + fold.fold_id)
        a_tilde[te] = exp[te] - m_a
        y_tilde[te] = y[te] - m_y
        covered[te] = True

    assert np.all(covered), "Every observation must be evaluated in exactly one held-out spatial fold."
    var_raw = float(np.var(exp, ddof=1))
    var_res = float(np.var(a_tilde, ddof=1))
    r2_oof = float(1.0 - var_res / max(var_raw, 1e-12))

    if r2_oof >= max_r2_collinearity or var_res < 1e-8:
        return ShiftPolicyResult(
            estimand_name, False,
            f"exposure_collinear_with_adjustment:oof_R2={r2_oof:.4f}>={max_r2_collinearity}",
            len(y), cv_plan.n_clusters, cv_plan.mode, cv_plan.buffer_um, purged_tot, delta,
            np.nan, np.nan, np.nan, np.nan, np.nan, r2_oof, float(np.sqrt(max(var_res, 0.0))), np.zeros(0),
            np.nan, np.nan, exp_sd, out_sd,
        )

    denom = float(np.mean(a_tilde ** 2))
    beta = float(np.mean(a_tilde * y_tilde) / denom)
    psi_beta = a_tilde * (y_tilde - beta * a_tilde) / denom
    eff = float(delta * beta)
    psi = delta * psi_beta + eff

    cov_b, df = _compute_se_and_df(psi_beta, xy, sid, cv_plan.cluster_ids, se_mode, block_size_um)
    var_beta = max(float(cov_b[0, 0]), 0.0)
    raw_se = float(np.sqrt(var_beta))
    d_se = max(float(delta_shift_se), 0.0)
    var_eff = (delta ** 2) * var_beta + (beta ** 2) * (d_se ** 2) + var_beta * (d_se ** 2)
    se = float(np.sqrt(max(var_eff, 0.0)))
    t_crit = float(stats.t.ppf(0.975, df=df))
    pval = float(2.0 * stats.t.sf(abs(eff) / max(se, 1e-12), df=df))
    return ShiftPolicyResult(
        estimand_name=estimand_name,
        evaluable=True,
        abstained_reason=None,
        n_eligible=len(y),
        n_clusters=df + 1 if se_mode == "shifted_blocks" and len(np.unique(sid)) < 3 else cv_plan.n_clusters,
        cv_mode=cv_plan.mode,
        buffer_um=cv_plan.buffer_um,
        purged_total=purged_tot,
        delta_shift=delta,
        effect=eff,
        se=se,
        ci_low=eff - t_crit * se,
        ci_high=eff + t_crit * se,
        pval=pval,
        residual_exposure_r2=r2_oof,
        residual_exposure_sd=float(np.sqrt(var_res)),
        psi=psi,
        raw_slope=beta,
        raw_se=raw_se,
        exposure_sd=exp_sd,
        outcome_sd=out_sd,
    )


def fit_trimmed_quantile_aipw(
    exposure: np.ndarray,
    outcome: np.ndarray,
    covariates: np.ndarray,
    xy_um: np.ndarray,
    sample_id: np.ndarray,
    max_exposure_radius_um: float,
    estimand_name: str = "trimmed_tertile_aipw",
    propensity_band: tuple[float, float] = (0.05, 0.95),
    min_trimmed_per_arm: int = 200,
    min_retained_fraction: float = 0.25,
    max_propensity_auc: float = 0.985,
    max_r2_collinearity: float = 0.95,
    nuisance_method: str = "cv_ridge",
    extra_buffer_um: float = 50.0,
    block_size_um: float = 500.0,
    n_splits: int = 4,
    partition_mode: str = "interleaved_2d",
    se_mode: str = "shifted_blocks",
    seed: int = 0,
) -> TrimmedQuantileAIPWResult:
    """Spatially buffered upper-vs-lower tertile AIPW with STRICT overlap enforcement (ZERO keep-all fallback)."""
    exp = np.asarray(exposure, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    X = np.asarray(covariates, dtype=np.float64)
    xy = np.asarray(xy_um, dtype=np.float64)
    sid = np.asarray(sample_id).astype(str)

    ok = np.isfinite(exp) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    exp, y, X, xy, sid = exp[ok], y[ok], X[ok], xy[ok], sid[ok]
    if len(y) < 2 * min_trimmed_per_arm:
        return TrimmedQuantileAIPWResult(estimand_name, False, f"insufficient_receivers:{len(y)}", 0, 0, 0, 0, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, 0, "none", np.nan, np.nan, np.nan, np.nan, np.nan)

    r2_lin_cont = float(LinearRegression().fit(X, exp).score(X, exp))
    if r2_lin_cont >= max_r2_collinearity:
        return TrimmedQuantileAIPWResult(
            estimand_name, False,
            f"positivity_violation:continuous_collinearity_R2={r2_lin_cont:.4f}>={max_r2_collinearity}",
            0, 0, 0, 0, 0.0, 0.0, 0.0, np.nan, 1.0, np.nan, np.nan, 0, "none", np.nan, np.nan, np.nan, np.nan, np.nan,
        )

    q33, q67 = np.quantile(exp, [1.0 / 3.0, 2.0 / 3.0])
    if q67 <= q33:
        return TrimmedQuantileAIPWResult(estimand_name, False, "tied_exposure_tertiles", 0, 0, 0, 0, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, 0, "none", np.nan, np.nan, np.nan, np.nan, np.nan)

    lo_m = exp <= q33
    hi_m = exp >= q67
    keep = lo_m | hi_m
    A = hi_m[keep].astype(int)
    yk, Xk, xyk, sidk = y[keep], X[keep], xy[keep], sid[keep]
    n_pre0, n_pre1 = int(np.sum(A == 0)), int(np.sum(A == 1))

    cv_plan = build_buffered_spatial_cv(
        xyk, sidk, max_exposure_radius_um=max_exposure_radius_um,
        extra_buffer_um=extra_buffer_um, block_size_um=block_size_um,
        n_splits=n_splits, partition_mode=partition_mode,
    )
    if not cv_plan.evaluable:
        return TrimmedQuantileAIPWResult(estimand_name, False, cv_plan.abstained_reason, n_pre0, n_pre1, 0, 0, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, cv_plan.n_clusters, cv_plan.mode, np.nan, np.nan, np.nan, np.nan, np.nan)

    e_hat = np.zeros(len(A), dtype=np.float64)
    m1_hat = np.zeros(len(A), dtype=np.float64)
    m0_hat = np.zeros(len(A), dtype=np.float64)

    for fold in cv_plan.folds:
        tr, te = fold.train_idx, fold.test_idx
        if np.sum(A[tr] == 1) < 20 or np.sum(A[tr] == 0) < 20:
            return TrimmedQuantileAIPWResult(estimand_name, False, f"fold_{fold.fold_id}_missing_treatment_arm", n_pre0, n_pre1, 0, 0, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, cv_plan.n_clusters, cv_plan.mode, np.nan, np.nan, np.nan, np.nan, np.nan)
        if nuisance_method in ("ridge", "cv_ridge", "matched_ridge", "ols", "matched_ols"):
            Xtr_s, Xte_s = _standardize_pair(Xk[tr], Xk[te])
            clf = LogisticRegression(C=0.5, max_iter=400, random_state=seed + fold.fold_id).fit(Xtr_s, A[tr])
            e_hat[te] = clf.predict_proba(Xte_s)[:, 1]
        else:
            clf = HistGradientBoostingClassifier(
                max_iter=90, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=0.1, random_state=seed + fold.fold_id
            ).fit(Xk[tr], A[tr])
            e_hat[te] = clf.predict_proba(Xk[te])[:, 1]
        reg_m = "cv_ridge" if nuisance_method in ("matched_ridge", "matched_ols") else nuisance_method
        m1_hat[te] = _fit_nuisance_reg(Xk[tr][A[tr] == 1], yk[tr][A[tr] == 1], Xk[te], reg_m, seed + 100 + fold.fold_id)
        m0_hat[te] = _fit_nuisance_reg(Xk[tr][A[tr] == 0], yk[tr][A[tr] == 0], Xk[te], reg_m, seed + 200 + fold.fold_id)

    auc = float(roc_auc_score(A, e_hat))
    lo_b, hi_b = propensity_band
    in_band = (e_hat > lo_b) & (e_hat < hi_b)
    n_t0 = int(np.sum(in_band & (A == 0)))
    n_t1 = int(np.sum(in_band & (A == 1)))
    ret_frac = float(np.mean(in_band))

    sd_pool = np.sqrt(0.5 * (np.var(Xk[A == 1], axis=0) + np.var(Xk[A == 0], axis=0))) + 1e-8
    smd_unw = float(np.max(np.abs(np.mean(Xk[A == 1], axis=0) - np.mean(Xk[A == 0], axis=0)) / sd_pool))

    if auc >= max_propensity_auc or n_t0 < min_trimmed_per_arm or n_t1 < min_trimmed_per_arm or ret_frac < min_retained_fraction:
        return TrimmedQuantileAIPWResult(
            estimand_name=estimand_name,
            evaluable=False,
            abstained_reason=f"positivity_violation:retained={ret_frac:.3f}(n0={n_t0},n1={n_t1}),auc={auc:.4f}",
            n_pre_trim_low=n_pre0, n_pre_trim_high=n_pre1,
            n_trimmed_low=n_t0, n_trimmed_high=n_t1,
            retained_fraction=ret_frac,
            kish_ess_low=0.0, kish_ess_high=0.0, max_ipw_weight=np.nan,
            propensity_auc=auc, max_abs_smd_unweighted=smd_unw, max_abs_smd_ipw=np.nan,
            n_clusters=cv_plan.n_clusters, cv_mode=cv_plan.mode,
            effect=np.nan, se=np.nan, ci_low=np.nan, ci_high=np.nan, pval=np.nan,
        )

    At = A[in_band]
    yt = yk[in_band]
    Xt = Xk[in_band]
    et = e_hat[in_band]
    m1t = m1_hat[in_band]
    m0t = m0_hat[in_band]
    cid_t = cv_plan.cluster_ids[in_band]
    xyt = xyk[in_band]
    sidt = sidk[in_band]

    w1 = 1.0 / et[At == 1]
    w0 = 1.0 / (1.0 - et[At == 0])
    ess1 = float((np.sum(w1) ** 2) / np.sum(w1 ** 2))
    ess0 = float((np.sum(w0) ** 2) / np.sum(w0 ** 2))
    max_w = float(max(np.max(w1), np.max(w0)))

    mu1_w = np.average(Xt[At == 1], weights=w1, axis=0)
    mu0_w = np.average(Xt[At == 0], weights=w0, axis=0)
    smd_ipw = float(np.max(np.abs(mu1_w - mu0_w) / sd_pool))

    psi = m1t - m0t + At * (yt - m1t) / et - (1 - At) * (yt - m0t) / (1.0 - et)
    eff = float(np.mean(psi))
    cov, df = _compute_se_and_df(psi, xyt, sidt, cid_t, se_mode, block_size_um)
    n_cl = len(np.unique(cid_t))
    se = float(np.sqrt(max(float(cov[0, 0]), 0.0)))
    t_crit = float(stats.t.ppf(0.975, df=df))
    pval = float(2.0 * stats.t.sf(abs(eff) / max(se, 1e-12), df=df))

    return TrimmedQuantileAIPWResult(
        estimand_name=estimand_name,
        evaluable=True,
        abstained_reason=None,
        n_pre_trim_low=n_pre0, n_pre_trim_high=n_pre1,
        n_trimmed_low=n_t0, n_trimmed_high=n_t1,
        retained_fraction=ret_frac,
        kish_ess_low=ess0, kish_ess_high=ess1, max_ipw_weight=max_w,
        propensity_auc=auc, max_abs_smd_unweighted=smd_unw, max_abs_smd_ipw=smd_ipw,
        n_clusters=n_cl, cv_mode=cv_plan.mode,
        effect=eff, se=se, ci_low=eff - t_crit * se, ci_high=eff + t_crit * se, pval=pval,
    )


def fit_joint_abundance_and_state(
    decomp: NeighborhoodDecomposition,
    outcome: np.ndarray,
    baseline_covariates: np.ndarray,
    displaced_reference: str,
    min_ring_total: int = 5,
    min_ring_senders: int = 2,
    include_contact_controls: bool = True,
    nuisance_method: str = "cv_ridge",
    extra_buffer_um: float = 50.0,
    block_size_um: float = 500.0,
    n_splits: int = 4,
    partition_mode: str = "interleaved_2d",
    se_mode: str = "shifted_blocks",
    seed: int = 0,
    within_group: np.ndarray | None = None,
) -> JointDecompositionResult:
    """Simultaneously estimate standardized Conditional Sender State, Reference-Specific Abundance,
    and their Interaction on IDENTICAL eligible receivers with joint spatially-clustered covariance.
    """
    if displaced_reference not in decomp.type_names:
        raise ValueError(f"Unknown reference {displaced_reference}; valid: {decomp.type_names}")
    if displaced_reference == decomp.sender_type:
        raise ValueError("Displaced reference cannot equal sender_type.")

    s_col = decomp.type_names.index(decomp.sender_type)
    r_col = decomp.type_names.index(displaced_reference)

    elig = (
        (decomp.n_ring_total >= min_ring_total)
        & (decomp.n_ring_sender >= min_ring_senders)
        & np.isfinite(decomp.ring_sender_state)
        & np.isfinite(outcome)
        & np.all(np.isfinite(baseline_covariates), axis=1)
    )
    if np.sum(elig) < 200:
        return JointDecompositionResult(False, f"insufficient_common_receivers:{int(np.sum(elig))}", displaced_reference, int(np.sum(elig)), 0, "none", *([np.nan] * 12), np.full((3, 3), np.nan))

    z_state = decomp.ring_sender_state[elig].astype(np.float64)
    pi_s = decomp.ring_composition[elig, s_col].astype(np.float64)
    z_std = (z_state - np.mean(z_state)) / max(np.std(z_state, ddof=1), 1e-8)
    pi_std = (pi_s - np.mean(pi_s)) / max(np.std(pi_s, ddof=1), 1e-8)
    D = np.column_stack([z_std, pi_std, z_std * pi_std])  # (n, 3)

    keep_comp_cols = [j for j in range(len(decomp.type_names)) if j not in (s_col, r_col)]
    H_parts = [baseline_covariates[elig].astype(np.float64), decomp.ring_composition[elig][:, keep_comp_cols].astype(np.float64)]
    if include_contact_controls:
        H_parts.append(decomp.n_contact_sender[elig, None].astype(np.float64))
        H_parts.append(decomp.contact_sender_state[elig, None].astype(np.float64))
    H = np.hstack(H_parts)

    y = np.asarray(outcome[elig], dtype=np.float64)
    xy = decomp.xy_um[elig]
    sid = decomp.sample_id[elig]

    if within_group is not None:
        # Remove core means after forming the interaction on the pooled SD scale.
        # Each core belongs to one held-out patient, so folds never share a core.
        groups = np.asarray(within_group)[elig]
        _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
        if len(np.unique(np.column_stack([groups, sid]).astype(str), axis=0)) != len(counts):
            raise ValueError("Each centering group must belong to a single specimen")
        design = np.column_stack([D, H, y])
        sums = np.zeros((len(counts), design.shape[1]))
        np.add.at(sums, inv, design)
        centered = design - (sums / counts[:, None])[inv]
        D, H, y = centered[:, :3], centered[:, 3:-1], centered[:, -1]

    if nuisance_method in ("matched_ols", "matched_ridge"):
        base_m = "ols" if nuisance_method == "matched_ols" else "cv_ridge"
        cids_single = sid if len(np.unique(sid)) >= 3 else assign_spatial_blocks(xy, sid, block_size_um=block_size_um)
        y_tilde = y - _fit_nuisance_reg(H, y, H, base_m, seed)
        D_tilde = np.column_stack([D[:, j] - _fit_nuisance_reg(H, D[:, j], H, base_m, seed + 100 * (j + 1)) for j in range(3)])
        mode_str = nuisance_method
        n_cl_report = len(np.unique(cids_single))
        cids_use = cids_single
    else:
        cv_plan = build_buffered_spatial_cv(
            xy, sid, max_exposure_radius_um=decomp.r_outer_um,
            extra_buffer_um=extra_buffer_um, block_size_um=block_size_um,
            n_splits=n_splits, partition_mode=partition_mode,
        )
        if not cv_plan.evaluable:
            return JointDecompositionResult(False, cv_plan.abstained_reason, displaced_reference, len(y), cv_plan.n_clusters, cv_plan.mode, *([np.nan] * 12), np.full((3, 3), np.nan))
        D_tilde = np.zeros_like(D)
        y_tilde = np.zeros_like(y)
        for fold in cv_plan.folds:
            tr, te = fold.train_idx, fold.test_idx
            y_tilde[te] = y[te] - _fit_nuisance_reg(H[tr], y[tr], H[te], nuisance_method, seed + fold.fold_id)
            for j in range(3):
                D_tilde[te, j] = D[te, j] - _fit_nuisance_reg(H[tr], D[tr, j], H[te], nuisance_method, seed + 100 * (j + 1) + fold.fold_id)
        mode_str = cv_plan.mode
        n_cl_report = cv_plan.n_clusters
        cids_use = cv_plan.cluster_ids

    Q = (D_tilde.T @ D_tilde) / float(len(y))
    if np.linalg.cond(Q) > 1e6:
        return JointDecompositionResult(False, "singular_joint_exposure_covariance", displaced_reference, len(y), n_cl_report, mode_str, *([np.nan] * 12), np.full((3, 3), np.nan))

    Q_inv = np.linalg.inv(Q)
    beta = Q_inv @ (D_tilde.T @ y_tilde / float(len(y)))
    resid = y_tilde - D_tilde @ beta
    psi_mat = beta[None, :] + (D_tilde * resid[:, None]) @ Q_inv.T
    cov3, df = _compute_se_and_df(psi_mat, xy, sid, cids_use, se_mode, block_size_um)

    se = np.sqrt(np.maximum(np.diag(cov3), 0.0))
    pvals = [float(2.0 * stats.t.sf(abs(beta[j]) / max(se[j], 1e-12), df=df)) for j in range(3)]

    c_vec = np.array([1.0, -1.0, 0.0])
    diff = float(c_vec @ beta)
    se_diff = float(np.sqrt(max(float(c_vec @ cov3 @ c_vec), 0.0)))
    pval_diff = float(2.0 * stats.t.sf(abs(diff) / max(se_diff, 1e-12), df=df))

    return JointDecompositionResult(
        evaluable=True,
        abstained_reason=None,
        displaced_reference=displaced_reference,
        n_eligible=len(y),
        n_clusters=df + 1 if se_mode == "shifted_blocks" and len(np.unique(sid)) < 3 else n_cl_report,
        cv_mode=mode_str,
        beta_state_1sd=float(beta[0]), se_state_1sd=float(se[0]), pval_state=pvals[0],
        beta_abundance_1sd=float(beta[1]), se_abundance_1sd=float(se[1]), pval_abundance=pvals[1],
        beta_interaction_1sd=float(beta[2]), se_interaction_1sd=float(se[2]), pval_interaction=pvals[2],
        diff_state_minus_abundance=diff, se_diff=se_diff, pval_diff=pval_diff,
        joint_cov_3x3=cov3,
    )
