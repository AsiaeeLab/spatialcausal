"""Unit and regression tests for SpatialCausal 2.1.

Tests:
1. No shared senders or boundary leakage across spatially buffered cross-fitting folds (both interleaved_2d and strip_1d).
2. Explicit machine-readable abstention (no silent keep-all or shuffled fallback) when positivity, overlap, or block count fails,
   including a targeted large-sample (n=2,000) propensity-overlap refusal test (Code Audit C05).
3. Exact unbiasedness of degree-standardized spillover under the Aronow-Samii heterogeneous-degree sharp null (4/15 counterexample).
4. Recovery of true conditional sender-state slopes, zero abundance slope, and matched-ridge agreement on synthetic tissue graphs.
5. Rejection of batch-confounded / zero-signal technical blanks (`Blank-37` regression test) by `fit_and_gate_surrogate`.
6. First-stage surrogate uncertainty `delta_shift_se` propagation via exact independent product variance.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from spatialcausal import (
    build_buffered_spatial_cv,
    build_neighborhood_decomposition,
    fit_sender_state_shift,
    fit_trimmed_quantile_aipw,
    fit_joint_abundance_and_state,
    fit_degree_standardized_spillover,
    fit_and_gate_surrogate,
)


def test_buffered_cv_zero_shared_senders_and_no_shuffled_fallback():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 3000, size=(1200, 2))
    sid = np.repeat("donor_1", 1200)
    for pmode in ("interleaved_2d", "strip_1d"):
        plan = build_buffered_spatial_cv(
            xy, sid, max_exposure_radius_um=75.0, extra_buffer_um=50.0,
            block_size_um=500.0, n_splits=4, partition_mode=pmode,
        )
        assert plan.evaluable
        assert plan.buffer_um == pytest.approx(200.0)
        for fold in plan.folds:
            nn = NearestNeighbors(n_neighbors=1).fit(xy[fold.test_idx])
            dists, _ = nn.kneighbors(xy[fold.train_idx])
            assert float(np.min(dists)) > 200.0

    # Tiny tissue that cannot support buffered blocks must abstain, NEVER shuffle!
    tiny_xy = rng.uniform(0, 100, size=(200, 2))
    plan_tiny = build_buffered_spatial_cv(tiny_xy, sid[:200], max_exposure_radius_um=75.0, block_size_um=500.0, n_splits=4)
    assert not plan_tiny.evaluable
    assert plan_tiny.abstained_reason is not None


def test_strict_positivity_and_large_sample_overlap_refusal():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 4000, size=(2000, 2))
    sid = np.repeat("s1", 2000)
    # 1. Exact closed-simplex collinearity -> must ABSTAIN with continuous_collinearity / collinear!
    pi = rng.dirichlet([2.0, 2.0, 2.0, 2.0], size=2000)
    exp = pi[:, 0]
    cov = pi[:, 1:]
    y = rng.normal(size=2000)

    res_shift = fit_sender_state_shift(exp, y, cov, xy, sid, max_exposure_radius_um=50.0, nuisance_method="ridge")
    assert not res_shift.evaluable
    assert "collinear" in (res_shift.abstained_reason or "")

    res_aipw = fit_trimmed_quantile_aipw(exp, y, cov, xy, sid, max_exposure_radius_um=50.0, nuisance_method="ridge")
    assert not res_aipw.evaluable
    assert "positivity_violation" in (res_aipw.abstained_reason or "")

    # 2. Large-sample (n=2,000 >> 2*200) non-collinear near-separation -> exercises retained_fraction < 0.25 overlap gate directly!
    cov2 = rng.normal(size=(2000, 3))
    exp2 = 2.8 * cov2[:, 0] + rng.normal(0, 0.9, size=2000)  # linear R2 ~ 0.90 < 0.95, but extreme tertiles fail propensity overlap!
    res_aipw_ov = fit_trimmed_quantile_aipw(exp2, y, cov2, xy, sid, max_exposure_radius_um=50.0, nuisance_method="ridge")
    assert not res_aipw_ov.evaluable
    assert "positivity_violation:retained=" in (res_aipw_ov.abstained_reason or "")


def test_degree_standardized_spillover_eliminates_aronow_samii_bias():
    rng = np.random.default_rng(42)
    n_deg1 = 1000
    n_deg2 = 1000
    n_senders = n_deg1 + 2 * n_deg2
    unit_treat = rng.binomial(1, 0.5, size=n_senders)
    unit_blk = np.repeat(["b1", "b2", "b3", "b4"], n_senders // 4)

    nt = np.zeros(n_deg1 + n_deg2, dtype=np.int32)
    nc = np.zeros(n_deg1 + n_deg2, dtype=np.int32)
    sender_to_rec = [np.empty(0, dtype=np.int64) for _ in range(n_senders)]

    for i in range(n_deg1):
        s = i
        sender_to_rec[s] = np.array([i], dtype=np.int64)
        nt[i] = unit_treat[s]
        nc[i] = 1 - unit_treat[s]
    for j in range(n_deg2):
        rec = n_deg1 + j
        s1 = n_deg1 + 2 * j
        s2 = n_deg1 + 2 * j + 1
        sender_to_rec[s1] = np.array([rec], dtype=np.int64)
        sender_to_rec[s2] = np.array([rec], dtype=np.int64)
        nt[rec] = unit_treat[s1] + unit_treat[s2]
        nc[rec] = (1 - unit_treat[s1]) + (1 - unit_treat[s2])

    y_null = np.concatenate([np.ones(n_deg1), 2.0 * np.ones(n_deg2)]) + rng.normal(0, 0.05, size=n_deg1 + n_deg2)
    naive_contrast = float(np.mean(y_null[nt >= 1]) - np.mean(y_null[nt == 0]))
    assert naive_contrast > 0.20

    rec_blk = np.tile(["b1", "b2", "b3", "b4"], (n_deg1 + n_deg2) // 4)
    rec_sid = np.repeat("mouse1", n_deg1 + n_deg2)
    X_cov = rng.normal(size=(n_deg1 + n_deg2, 2))

    res = fit_degree_standardized_spillover(
        y_null, nt, nc, np.zeros_like(nt), X_cov, rec_blk, rec_sid,
        sender_to_receivers=sender_to_rec, unit_is_treated=unit_treat, unit_block_id=unit_blk,
        max_sender_degree_stratum=2, n_permutations=200, seed=0,
    )
    assert res.evaluable
    assert abs(res.theta_standardized) < 0.02
    assert res.ri_pval > 0.10


def test_joint_recovery_and_matched_ridge_agreement():
    rng = np.random.default_rng(11)
    n = 2400
    xy = rng.uniform(0, 3600, size=(n, 2))
    sid = np.repeat("specimen_A", n)
    types = rng.choice(["tumor", "CD8_T", "endothelial", "stroma"], size=n, p=[0.45, 0.25, 0.15, 0.15])
    z_snd = rng.normal(size=n)
    decomp = build_neighborhood_decomposition(
        xy, sid, types, z_snd, types == "tumor",
        sender_type="CD8_T", type_order=["tumor", "CD8_T", "endothelial", "stroma"],
        r_inner_um=15.0, r_outer_um=75.0,
    )
    elig = (decomp.n_ring_total >= 4) & (decomp.n_ring_sender >= 1) & np.isfinite(decomp.ring_sender_state)
    cov = rng.normal(size=(len(decomp.receiver_idx), 2))
    s_std = np.nan_to_num((decomp.ring_sender_state - np.nanmean(decomp.ring_sender_state[elig])) / np.nanstd(decomp.ring_sender_state[elig]))
    y = 0.30 * s_std + 0.25 * cov[:, 0] + rng.normal(0, 0.5, size=len(decomp.receiver_idx))

    jr_dml = fit_joint_abundance_and_state(decomp, y, cov, displaced_reference="endothelial", min_ring_total=4, min_ring_senders=1, nuisance_method="hgbt")
    jr_rdg = fit_joint_abundance_and_state(decomp, y, cov, displaced_reference="endothelial", min_ring_total=4, min_ring_senders=1, nuisance_method="matched_ridge")
    assert jr_dml.evaluable and jr_rdg.evaluable
    assert abs(jr_dml.beta_state_1sd - 0.30) < 0.06
    assert abs(jr_dml.beta_state_1sd - jr_rdg.beta_state_1sd) < 0.03
    assert abs(jr_dml.beta_abundance_1sd) < 0.06


def test_blank_batch_confounded_surrogate_rejected_and_delta_se_propagation():
    rng = np.random.default_rng(7)
    n = 800
    batch_tr = rng.binomial(1, 0.5, size=n)
    batch_ga = rng.binomial(1, 0.5, size=n)
    y_tr = rng.binomial(1, np.where(batch_tr == 1, 0.45, 0.05))
    y_ga = rng.binomial(1, np.where(batch_ga == 1, 0.45, 0.05))
    X_tr = rng.normal(size=(n, 20)) + 1.5 * batch_tr[:, None]
    X_ga = rng.normal(size=(n, 20)) + 1.5 * batch_ga[:, None]

    gate = fit_and_gate_surrogate(X_tr, y_tr, X_ga, y_ga, batch_ga, "Blank-37", is_blank_or_control=True)
    assert not gate.passed_gate
    assert "weak_or_batch_confounded" in gate.gate_reason

    # Verify delta_shift_se strictly increases SE according to exact product variance formula
    xy = rng.uniform(0, 3000, size=(1000, 2))
    sid = np.repeat("s1", 1000)
    exp = rng.normal(size=1000)
    cov = rng.normal(size=(1000, 2))
    y = 0.4 * exp + rng.normal(0, 0.5, size=1000)
    r0 = fit_sender_state_shift(exp, y, cov, xy, sid, 50.0, delta_shift=1.5, delta_shift_se=0.0, nuisance_method="matched_ridge")
    r1 = fit_sender_state_shift(exp, y, cov, xy, sid, 50.0, delta_shift=1.5, delta_shift_se=0.3, nuisance_method="matched_ridge")
    expected_var = (1.5 ** 2) * (r0.raw_se ** 2) + (r0.raw_slope ** 2) * (0.3 ** 2) + (r0.raw_se ** 2) * (0.3 ** 2)
    assert r1.se == pytest.approx(np.sqrt(expected_var), rel=1e-6)
    assert r1.se > r0.se
