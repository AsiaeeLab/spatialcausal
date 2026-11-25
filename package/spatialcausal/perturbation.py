"""SpatialCausal 2.0: Experimental Spillover Estimands, Assignment-Unit Randomization Inference,
and Out-of-Sample Guide-Shift Surrogate Calibration.

Implements:
1. Horvitz-Thompson & degree/block-standardized experimental neighbor spillover contrast (theta_HT),
   eliminating the Aronow-Samii degree-selection bias under heterogeneous sender densities.
2. Assignment-unit randomization inference (rebuilding receiver exposures after permuting labels at the
   documented experimental unit—transduced sender cell or lesion component—within biological blocks).
3. Three-way biological split Surrogate Bridge:
   - Train split: learns sender perturbation state surrogate w_g.
   - Gate split: measures held-out within-specimen first-stage shift Delta_g (guide g vs control),
     checks Blank/technical specificity, and rejects unidentifiable surrogates before outcome inspection.
   - Eval split: integrates the spatially buffered observational sender-state slope over Delta_g
     on the identical eligible receiver cohort and outcome scale as theta_HT.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .estimands import fit_sender_state_shift
from .spatial_cv import cluster_robust_covariance


@dataclass(frozen=True, slots=True)
class ExperimentalSpilloverResult:
    guide_name: str
    control_name: str
    outcome_name: str
    assignment_unit_kind: str  # "randomized_sender_cell" or "conditional_component_sensitivity"
    n_receivers_treated: int
    n_receivers_control: int
    n_units_treated: int
    n_units_control: int
    n_specimens: int
    theta_standardized: float
    se_cluster: float
    ci_low: float
    ci_high: float
    ri_pval: float
    ri_se: float
    evaluable: bool
    abstained_reason: str | None = None


@dataclass(frozen=True, slots=True)
class SurrogateGateResult:
    perturbation_name: str
    is_blank_or_control: bool
    n_train_treated: int
    n_train_control: int
    n_gate_treated: int
    n_gate_control: int
    oos_auc: float
    oos_shift_delta: float
    oos_shift_se: float
    oos_shift_tstat: float
    batch_confound_auc: float
    passed_gate: bool
    gate_reason: str
    weights: np.ndarray
    intercept: float


def fit_degree_standardized_spillover(
    receiver_outcome: np.ndarray,
    receiver_treated_senders: np.ndarray,
    receiver_control_senders: np.ndarray,
    receiver_other_senders: np.ndarray,
    receiver_baseline_covariates: np.ndarray,
    receiver_block_id: np.ndarray,
    receiver_sample_id: np.ndarray,
    sender_to_receivers: list[np.ndarray] | None = None,
    unit_is_treated: np.ndarray | None = None,
    unit_block_id: np.ndarray | None = None,
    guide_name: str = "KO",
    control_name: str = "Control",
    outcome_name: str = "Y",
    assignment_unit_kind: str = "randomized_sender_cell",
    exclude_mixed_other_guides: bool = True,
    max_sender_degree_stratum: int = 3,
    n_permutations: int = 1000,
    min_units_per_arm: int = 10,
    min_receivers_per_arm: int = 25,
    seed: int = 0,
) -> ExperimentalSpilloverResult:
    """Estimate degree- and block-standardized neighbor perturbation spillover + exact unit-level RI.

    Contrasts unperturbed/control-bearing receivers whose transduced neighbor count `m_i = n_treated + n_ctrl`
    in the target ring is matched across strata `m_i in {1, ..., max_sender_degree_stratum}`, comparing pure
    guide-k exposure (`n_treated == m_i, n_ctrl == 0`) against pure control exposure (`n_ctrl == m_i, n_treated == 0`),
    standardized to the pooled receiver degree-by-block distribution.
    """
    y = np.asarray(receiver_outcome, dtype=np.float64)
    nt = np.asarray(receiver_treated_senders, dtype=np.int32)
    nc = np.asarray(receiver_control_senders, dtype=np.int32)
    no = np.asarray(receiver_other_senders, dtype=np.int32)
    X = np.asarray(receiver_baseline_covariates, dtype=np.float64)
    blk = np.asarray(receiver_block_id).astype(str)
    sid = np.asarray(receiver_sample_id).astype(str)

    m_tot = nt + nc
    pure_t = (nt >= 1) & (nc == 0) & (m_tot <= max_sender_degree_stratum)
    pure_c = (nc >= 1) & (nt == 0) & (m_tot <= max_sender_degree_stratum)
    if exclude_mixed_other_guides:
        pure_t = pure_t & (no == 0)
        pure_c = pure_c & (no == 0)

    elig = (pure_t | pure_c) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    n_rt = int(np.sum(elig & pure_t))
    n_rc = int(np.sum(elig & pure_c))
    n_spec = len(np.unique(sid[elig])) if np.any(elig) else 0

    n_ut = int(np.sum(unit_is_treated == 1)) if unit_is_treated is not None else n_rt
    n_uc = int(np.sum(unit_is_treated == 0)) if unit_is_treated is not None else n_rc

    if n_ut < min_units_per_arm or n_uc < min_units_per_arm or n_rt < min_receivers_per_arm or n_rc < min_receivers_per_arm:
        return ExperimentalSpilloverResult(
            guide_name, control_name, outcome_name, assignment_unit_kind,
            n_rt, n_rc, n_ut, n_uc, n_spec,
            np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
            False, f"insufficient_experimental_support:units=({n_ut},{n_uc}),receivers=({n_rt},{n_rc})",
        )

    sub_idx = np.where(elig)[0]
    ys = y[sub_idx]
    Zs = pure_t[sub_idx].astype(int)
    ms = m_tot[sub_idx]
    Xs = X[sub_idx]
    blks = blk[sub_idx]

    # Covariate + exact degree-stratum + block residualization (Lin / Horvitz-Thompson stratum standardization)
    deg_dummies = np.column_stack([(ms == d).astype(np.float64) for d in range(2, max_sender_degree_stratum + 1)]) if max_sender_degree_stratum >= 2 else np.zeros((len(ys), 0))
    blk_u, blk_inv = np.unique(blks, return_inverse=True)
    # Within-block & degree stratum Horvitz-Thompson / Hajek inverse propensity weights!
    strata_labels = np.array([f"{b}::m{m}" for b, m in zip(blks, ms)], dtype=object)
    st_u, st_inv = np.unique(strata_labels, return_inverse=True)
    p_stratum = np.zeros(len(ys), dtype=np.float64)
    valid_st = np.ones(len(ys), dtype=bool)
    for k_st in range(len(st_u)):
        sm = st_inv == k_st
        n1s = np.sum(Zs[sm] == 1)
        n0s = np.sum(Zs[sm] == 0)
        if n1s == 0 or n0s == 0:
            # Fall back to global degree-stratum propensity if fine block lacks one arm, or drop if desired
            dm = ms == ms[sm][0]
            n1d, n0d = np.sum(Zs[dm] == 1), np.sum(Zs[dm] == 0)
            if n1d == 0 or n0d == 0:
                valid_st[sm] = False
            else:
                p_stratum[sm] = n1d / float(n1d + n0d)
        else:
            p_stratum[sm] = n1s / float(n1s + n0s)

    if np.sum(valid_st) < (min_receivers_per_arm * 2):
        return ExperimentalSpilloverResult(
            guide_name, control_name, outcome_name, assignment_unit_kind,
            n_rt, n_rc, n_ut, n_uc, n_spec,
            np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
            False, "no_common_degree_stratum_support",
        )

    ys, Zs, Xs, blks, p_stratum, sub_idx = ys[valid_st], Zs[valid_st], Xs[valid_st], blks[valid_st], p_stratum[valid_st], sub_idx[valid_st]
    X_full = StandardScaler().fit_transform(np.hstack([Xs, deg_dummies[valid_st] if deg_dummies.shape[1] else np.zeros((len(ys), 0))]))
    y_res = ys - Ridge(alpha=10.0).fit(X_full, ys).predict(X_full)

    # Hajek degree-standardized estimator on covariate-residualized outcome
    w1 = np.where(Zs == 1, 1.0 / np.clip(p_stratum, 0.02, 0.98), 0.0)
    w0 = np.where(Zs == 0, 1.0 / np.clip(1.0 - p_stratum, 0.02, 0.98), 0.0)
    mu1 = float(np.sum(w1 * y_res) / np.sum(w1))
    mu0 = float(np.sum(w0 * y_res) / np.sum(w0))
    theta = mu1 - mu0

    # Cluster-robust SE across spatial blocks (propagating shared-sender correlation!)
    n_tot = len(ys)
    psi = (w1 / np.mean(w1)) * (y_res - mu1) - (w0 / np.mean(w0)) * (y_res - mu0) + theta
    cov = cluster_robust_covariance(psi, blks)
    n_cl = len(np.unique(blks))
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    t_crit = float(stats.t.ppf(0.975, df=max(n_cl - 1, 1)))

    # Assignment-unit Randomization Inference (permuting unit_is_treated within unit_block_id and rebuilding exposures!)
    rng = np.random.default_rng(seed)
    ri_p, ri_se = np.nan, np.nan
    if sender_to_receivers is not None and unit_is_treated is not None and unit_block_id is not None:
        # Map global receiver indices to full-array residualized y (0 outside sub_idx, tracked via indicator)
        in_eval = np.zeros(len(receiver_outcome), dtype=bool)
        in_eval[sub_idx] = True
        y_full_res = np.zeros(len(receiver_outcome), dtype=np.float64)
        y_full_res[sub_idx] = y_res
        p_full = np.ones(len(receiver_outcome), dtype=np.float64) * 0.5
        p_full[sub_idx] = p_stratum

        u_treat = np.asarray(unit_is_treated, dtype=int)
        u_blk = np.asarray(unit_block_id).astype(str)
        uniq_ub = np.unique(u_blk)

        perm_thetas = np.empty(n_permutations, dtype=np.float64)
        for b_it in range(n_permutations):
            p_u = u_treat.copy()
            for ub in uniq_ub:
                bm = u_blk == ub
                if np.sum(bm) > 1:
                    p_u[bm] = rng.permutation(p_u[bm])
            # Rebuild treated vs control counts at eligible receivers!
            nt_p = np.zeros(len(receiver_outcome), dtype=np.int32)
            nc_p = np.zeros(len(receiver_outcome), dtype=np.int32)
            for u_i, rec_arr in enumerate(sender_to_receivers):
                if len(rec_arr) == 0:
                    continue
                if p_u[u_i] == 1:
                    nt_p[rec_arr] += 1
                else:
                    nc_p[rec_arr] += 1
            pt = in_eval & (nt_p >= 1) & (nc_p == 0)
            pc = in_eval & (nc_p >= 1) & (nt_p == 0)
            if np.any(pt) and np.any(pc):
                wt1 = 1.0 / np.clip(p_full[pt], 0.02, 0.98)
                wt0 = 1.0 / np.clip(1.0 - p_full[pc], 0.02, 0.98)
                perm_thetas[b_it] = float(np.average(y_full_res[pt], weights=wt1) - np.average(y_full_res[pc], weights=wt0))
            else:
                perm_thetas[b_it] = 0.0
        ri_se = float(np.std(perm_thetas, ddof=1))
        ri_p = float((1 + np.sum(np.abs(perm_thetas) >= abs(theta))) / float(n_permutations + 1))

    return ExperimentalSpilloverResult(
        guide_name=guide_name,
        control_name=control_name,
        outcome_name=outcome_name,
        assignment_unit_kind=assignment_unit_kind,
        n_receivers_treated=int(np.sum(Zs == 1)),
        n_receivers_control=int(np.sum(Zs == 0)),
        n_units_treated=n_ut,
        n_units_control=n_uc,
        n_specimens=n_spec,
        theta_standardized=theta,
        se_cluster=se,
        ci_low=theta - t_crit * se,
        ci_high=theta + t_crit * se,
        ri_pval=ri_p,
        ri_se=ri_se,
        evaluable=True,
        abstained_reason=None,
    )


def fit_and_gate_surrogate(
    X_train: np.ndarray,
    y_train_binary: np.ndarray,
    X_gate: np.ndarray,
    y_gate_binary: np.ndarray,
    gate_batch_id: np.ndarray,
    perturbation_name: str,
    is_blank_or_control: bool = False,
    min_oos_tstat: float = 3.0,
    min_net_auc_over_batch: float = 0.05,
    min_oos_auc: float = 0.58,
    l2_C: float = 0.05,
) -> SurrogateGateResult:
    """Train a locked linear sender-state surrogate on Train biological units and validate its
    first-stage shift Delta_g AND batch-specificity on Gate biological units BEFORE touching outcomes!
    """
    n_tr1, n_tr0 = int(np.sum(y_train_binary == 1)), int(np.sum(y_train_binary == 0))
    n_ga1, n_ga0 = int(np.sum(y_gate_binary == 1)), int(np.sum(y_gate_binary == 0))
    if n_tr1 < 20 or n_tr0 < 20 or n_ga1 < 15 or n_ga0 < 15:
        return SurrogateGateResult(
            perturbation_name, is_blank_or_control, n_tr1, n_tr0, n_ga1, n_ga0,
            np.nan, np.nan, np.nan, np.nan, np.nan, False,
            f"insufficient_first_stage_cells:train=({n_tr1},{n_tr0}),gate=({n_ga1},{n_ga0})",
            np.zeros(X_train.shape[1]), 0.0,
        )

    sc = StandardScaler().fit(X_train)
    clf = LogisticRegression(C=l2_C, max_iter=400, random_state=0).fit(sc.transform(X_train), y_train_binary)
    w = (clf.coef_.ravel() / np.maximum(sc.scale_, 1e-8)).astype(np.float64)
    b = float(clf.intercept_[0] - np.dot(w, sc.mean_))

    scores_gate = X_gate @ w + b
    oos_auc = float(roc_auc_score(y_gate_binary, scores_gate))

    # Within-batch residualized first-stage shift Delta_g (prevents batch/section imbalance from faking a surrogate!)
    b_dum = np.column_stack([gate_batch_id == u for u in np.unique(gate_batch_id)[1:]]).astype(np.float64) if len(np.unique(gate_batch_id)) > 1 else np.zeros((len(scores_gate), 0))
    if b_dum.shape[1] > 0:
        s_res = scores_gate - Ridge(alpha=1.0).fit(b_dum, scores_gate).predict(b_dum)
        # Check how much batch alone predicts y_gate_binary (catches Blank-37 batch/FOV artifacts!)
        batch_clf = LogisticRegression(C=1.0, max_iter=200).fit(b_dum, y_gate_binary)
        batch_auc = float(roc_auc_score(y_gate_binary, batch_clf.predict_proba(b_dum)[:, 1]))
        within_batch_auc = float(roc_auc_score(y_gate_binary, s_res))
    else:
        s_res = scores_gate - np.mean(scores_gate)
        batch_auc = 0.50
        within_batch_auc = oos_auc

    s1 = s_res[y_gate_binary == 1]
    s0 = s_res[y_gate_binary == 0]
    delta = float(np.mean(s1) - np.mean(s0))
    se = float(np.sqrt(np.var(s1, ddof=1) / len(s1) + np.var(s0, ddof=1) / len(s0)))
    tstat = delta / max(se, 1e-8)

    passed = (
        (within_batch_auc >= min_oos_auc)
        & (tstat >= min_oos_tstat)
        & ((within_batch_auc - 0.50) >= min_net_auc_over_batch or batch_auc < 0.55)
    )
    if not passed:
        reason = f"weak_or_batch_confounded_surrogate:within_batch_auc={within_batch_auc:.3f},t={tstat:.2f},batch_auc={batch_auc:.3f}"
    else:
        reason = "passed_within_specimen_first_stage_gate"

    return SurrogateGateResult(
        perturbation_name=perturbation_name,
        is_blank_or_control=is_blank_or_control,
        n_train_treated=n_tr1,
        n_train_control=n_tr0,
        n_gate_treated=n_ga1,
        n_gate_control=n_ga0,
        oos_auc=within_batch_auc,
        oos_shift_delta=delta,
        oos_shift_se=se,
        oos_shift_tstat=tstat,
        batch_confound_auc=batch_auc,
        passed_gate=bool(passed),
        gate_reason=reason,
        weights=w,
        intercept=b,
    )
