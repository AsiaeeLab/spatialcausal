#!/usr/bin/env python3
"""P5 Multi-Donor Human Tumor Validation: 35-Patient, 140-Core Human Colorectal Cancer (CRC)
CODEX Cohort (Schurch et al., Cell 2020; 251,028 QC-passed single cells).

Evaluates SpatialCausal 2.0 across 35 independent human donors with:
  1. Strict physical isolation within each of the 140 TMA cores (0.377442 um/px) + core-edge guard.
  2. Donor-grouped cross-fitting (5-fold GroupKFold by patient_id — zero donor leakage!) and
     donor-level Liang-Zeger cluster-robust inference across all 35 patients.
  3. Joint Abundance-vs-State Decomposition across 4 displaced references (stroma_muscle,
     myeloid_macrophage, endothelial, tumor_epithelial) on THREE canonical IFN-gamma-inducible
     epithelial protein targets (HLA-DR, PD-L1, IDO-1) vs THREE T-cell lineage bleed controls
     (CD8, CD3, CD45), plus author-gated CD8 state sensitivity (CD8+PD-1+ / ICOS+ / Ki67+).
  4. Patient-by-patient donor forest plot estimates + DerSimonian-Laird random-effects meta-analysis
     + CLR vs DII clinical immune-architecture stratification.
  5. Cross-core / cross-patient Region-Prioritization Reversal across abundance-matched TMA cores.
"""
from __future__ import annotations
import os, sys, json, time
from dataclasses import replace
from pathlib import Path
import analysis_paths as paths

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("TMPDIR", os.environ.get("SPATIALCAUSAL_CACHE", "/tmp"))

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
sys.path.insert(0, str(PAPER_DIR / "package"))

import numpy as np
import pandas as pd
from scipy import stats

from spatialcausal import (
    build_neighborhood_decomposition,
    fit_joint_abundance_and_state,
    fit_sender_state_shift,
    fit_trimmed_quantile_aipw,
)

OUT_DIR = paths.ANALYSES / "p5_multidonor_crc_codex"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UM_PER_PX = 0.377442  # Keyence BZ-X710 20x CODEX physical pixel calibration (Schurch et al., Cell 2020)


def map_cell_type(cname: str) -> str:
    if cname == "tumor cells":
        return "tumor_epithelial"
    if cname == "CD8+ T cells":
        return "CD8_T_cell"
    if cname in ("CD4+ T cells CD45RO+", "Tregs", "CD4+ T cells", "CD3+ T cells", "CD4+ T cells GATA3+"):
        return "CD4_T_Treg"
    if "macrophages" in cname or "monocytes" in cname or "DCs" in cname:
        return "myeloid_macrophage"
    if cname in ("smooth muscle", "stroma", "adipocytes", "nerves"):
        return "stroma_muscle"
    if cname == "granulocytes":
        return "granulocyte"
    if cname in ("B cells", "plasma cells"):
        return "B_plasma"
    if cname in ("vasculature", "lymphatics"):
        return "endothelial"
    return "other_ambiguous"


def dersimonian_laird(betas: np.ndarray, ses: np.ndarray) -> dict:
    ok = np.isfinite(betas) & np.isfinite(ses) & (ses > 1e-6)
    b, s = betas[ok], ses[ok]
    k = len(b)
    if k < 2:
        return {"k": int(k), "re_mean": np.nan, "re_se": np.nan, "re_pval": np.nan, "I2_pct": np.nan, "tau2": np.nan}
    w_fe = 1.0 / (s ** 2)
    mu_fe = float(np.sum(w_fe * b) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (b - mu_fe) ** 2))
    c_denom = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - (k - 1)) / max(c_denom, 1e-10))
    w_re = 1.0 / (s ** 2 + tau2)
    mu_re = float(np.sum(w_re * b) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    pval_re = float(2.0 * stats.norm.sf(abs(mu_re / max(se_re, 1e-12))))
    i2 = max(0.0, (Q - (k - 1)) / max(Q, 1e-10)) * 100.0
    return {
        "k_patients": int(k),
        "fe_mean": round(mu_fe, 4),
        "re_mean": round(mu_re, 4),
        "re_se": round(se_re, 4),
        "re_ci_low": round(mu_re - 1.96 * se_re, 4),
        "re_ci_high": round(mu_re + 1.96 * se_re, 4),
        "re_pval": pval_re,
        "Q_stat": round(Q, 2),
        "I2_pct": round(i2, 1),
        "tau2": round(tau2, 5),
    }


def hksj_random_effects(betas: np.ndarray, ses: np.ndarray) -> dict:
    """Hartung-Knapp-Sidik-Jonkman small-sample random-effects meta-analysis sensitivity."""
    ok = np.isfinite(betas) & np.isfinite(ses) & (ses > 1e-6)
    b, s = betas[ok], ses[ok]
    k = len(b)
    if k < 2:
        return {"k_donors": k}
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
        "re_mean": mu_re,
        "hksj_se": se_hksj,
        "hksj_ci_low": mu_re - t_crit * se_hksj,
        "hksj_ci_high": mu_re + t_crit * se_hksj,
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


def main():
    t0 = time.time()
    csv_path = paths.DATA / "crc_codex_schurch" / "CRC_clusters_neighborhoods_markers.csv"
    need_cols = [
        "patients", "groups", "spots", "Region", "ClusterName", "X:X", "Y:Y", "size:size",
        "Granzyme B - cytotoxicity:Cyc_13_ch_2",
        "PD-1 - checkpoint:Cyc_12_ch_4",
        "LAG-3 - checkpoint:Cyc_8_ch_4",
        "ICOS - costimulator:Cyc_14_ch_4",
        "T-bet - Th1 cells:Cyc_4_ch_3",
        "Ki67 - proliferation:Cyc_5_ch_4",
        "HLA-DR - MHC-II:Cyc_5_ch_2",
        "PD-L1 - checkpoint:Cyc_5_ch_3",
        "IDO-1 - metabolism:Cyc_9_ch_4",
        "Cytokeratin - epithelia:Cyc_10_ch_2",
        "CD8 - cytotoxic T cells:Cyc_3_ch_2",
        "CD3 - T cells:Cyc_16_ch_4",
        "CD45 - hematopoietic cells:Cyc_4_ch_2",
        "HOECHST1:Cyc_1_ch_1",
        "CD8+PD-1+", "CD8+ICOS+", "CD8+Ki67+",
    ]
    df_raw = pd.read_csv(csv_path, usecols=need_cols)
    # Exclude imaging 'dirt' artifact cluster
    df = df_raw[df_raw["ClusterName"] != "dirt"].reset_index(drop=True)
    n_all = len(df)
    ctypes = np.array([map_cell_type(c) for c in df["ClusterName"].astype(str)], dtype=object)
    spots = df["spots"].astype(str).to_numpy()
    patients = np.array([f"P{int(p):02d}" for p in df["patients"].to_numpy()], dtype=object)
    groups = df["groups"].to_numpy(dtype=int)  # 1 = CLR, 2 = DII

    xy_um = np.column_stack([
        df["X:X"].to_numpy(dtype=np.float64) * UM_PER_PX,
        df["Y:Y"].to_numpy(dtype=np.float64) * UM_PER_PX,
    ])

    # Flag TMA core interior (> 15 um from core bounding box)
    not_core_edge = np.ones(n_all, dtype=bool)
    for sp in np.unique(spots):
        sm = spots == sp
        sx, sy = xy_um[sm, 0], xy_um[sm, 1]
        not_core_edge[sm] = (
            (sx > np.min(sx) + 15.0) & (sx < np.max(sx) - 15.0)
            & (sy > np.min(sy) + 15.0) & (sy < np.max(sy) - 15.0)
        )

    def log_m(col: str) -> np.ndarray:
        # CODEX background-subtracted fluorescence: arcsinh(x / 150) standard transform (sensitivity: log1p(clip(x,0)))
        v = df[col].to_numpy(dtype=np.float64)
        return np.arcsinh(v / 150.0)

    is_cd8 = ctypes == "CD8_T_cell"

    def z_cd8(arr: np.ndarray) -> np.ndarray:
        mu = float(np.mean(arr[is_cd8]))
        sd = float(np.std(arr[is_cd8], ddof=1)) + 1e-8
        return (arr - mu) / sd

    # Continuous multi-marker CD8 functional effector/checkpoint state
    eff_cd8 = (
        0.35 * z_cd8(log_m("Granzyme B - cytotoxicity:Cyc_13_ch_2"))
        + 0.25 * z_cd8(log_m("PD-1 - checkpoint:Cyc_12_ch_4"))
        + 0.15 * z_cd8(log_m("LAG-3 - checkpoint:Cyc_8_ch_4"))
        + 0.15 * z_cd8(log_m("ICOS - costimulator:Cyc_14_ch_4"))
        + 0.10 * z_cd8(log_m("T-bet - Th1 cells:Cyc_4_ch_3"))
    )

    # Author-gated binary/ordinal CD8 functional state from Schurch et al.
    gated_cd8 = (
        df["CD8+PD-1+"].to_numpy(dtype=np.float64)
        + df["CD8+ICOS+"].to_numpy(dtype=np.float64)
        + df["CD8+Ki67+"].to_numpy(dtype=np.float64)
    )

    rec_mask = (ctypes == "tumor_epithelial") & not_core_edge
    rec_idx = np.where(rec_mask)[0]
    type_order = sorted(np.unique(ctypes).tolist())

    print(f"CRC CODEX: {n_all} QC cells across {len(np.unique(patients))} patients & {len(np.unique(spots))} TMA cores.")
    print(f"Core-interior pure tumor_epithelial receivers: {len(rec_idx)}; CD8+ T senders: {int(np.sum(is_cd8))}.")

    # Build physical neighborhoods strictly within each of the 140 TMA cores (`spots`)!
    decomp = build_neighborhood_decomposition(
        xy_um, spots, ctypes, eff_cd8, rec_mask,
        sender_type="CD8_T_cell", type_order=type_order,
        r_inner_um=15.0, r_outer_um=75.0,
    )
    # Set specimen grouping to `patients` (35 independent human donors!) for GroupKFold & Liang-Zeger clustering!
    decomp = replace(decomp, sample_id=patients[rec_idx])

    decomp_author_gated = build_neighborhood_decomposition(
        xy_um, spots, ctypes, gated_cd8, rec_mask,
        sender_type="CD8_T_cell", type_order=type_order,
        r_inner_um=15.0, r_outer_um=75.0,
    )
    decomp_author_gated = replace(decomp_author_gated, sample_id=patients[rec_idx])

    # Exposure- and outcome-BLIND baseline receiver covariates: cell size + nuclear DNA stain + cytokeratin lineage intensity
    X_blind = np.column_stack([
        np.log1p(np.maximum(df["size:size"].to_numpy(dtype=np.float64)[rec_idx], 1.0)),
        log_m("HOECHST1:Cyc_1_ch_1")[rec_idx],
        log_m("Cytokeratin - epithelia:Cyc_10_ch_2")[rec_idx],
    ])

    outcomes_raw = {
        "HLA-DR_prot": log_m("HLA-DR - MHC-II:Cyc_5_ch_2")[rec_idx],
        "PD-L1_prot": log_m("PD-L1 - checkpoint:Cyc_5_ch_3")[rec_idx],
        "IDO-1_prot": log_m("IDO-1 - metabolism:Cyc_9_ch_4")[rec_idx],
        "Ki67_prot": log_m("Ki67 - proliferation:Cyc_5_ch_4")[rec_idx],
        "NC_BLEED_CD8_prot": log_m("CD8 - cytotoxic T cells:Cyc_3_ch_2")[rec_idx],
        "NC_BLEED_CD3_prot": log_m("CD3 - T cells:Cyc_16_ch_4")[rec_idx],
        "NC_BLEED_CD45_prot": log_m("CD45 - hematopoietic cells:Cyc_4_ch_2")[rec_idx],
    }
    # Standardize outcomes to SD = 1 across tumor receivers so effect sizes across markers & platforms are directly comparable in outcome SDs!
    outcomes = {k: (v - np.mean(v)) / (np.std(v, ddof=1) + 1e-8) for k, v in outcomes_raw.items()}

    # Shared scale and donor folds for Fig. 6 sensitivity analyses.
    bleed = np.column_stack([outcomes[f"NC_BLEED_{m}_prot"] for m in ("CD8","CD3","CD45")])
    sensitivity = []
    for inner, outer, score, within, adjust in [
        (15, 75, "multimarker", False, False), (15, 75, "multimarker", True, False),
        (15, 75, "multimarker", True, True), (35, 100, "multimarker", True, True),
        (15, 75, "granzyme_B", False, False),
    ]:
        dc = decomp
        if outer != 75 or score == "granzyme_B":
            mark = eff_cd8 if score == "multimarker" else z_cd8(log_m("Granzyme B - cytotoxicity:Cyc_13_ch_2"))
            dc = build_neighborhood_decomposition(xy_um, spots, ctypes, mark, rec_mask,
                                                  "CD8_T_cell", type_order, inner, outer)
            dc = replace(dc, sample_id=patients[rec_idx])
        for name in ("HLA-DR_prot", "PD-L1_prot", "IDO-1_prot"):
            fit = fit_joint_abundance_and_state(
                dc, outcomes[name], np.column_stack([X_blind, bleed]) if adjust else X_blind,
                displaced_reference="stroma_muscle", min_ring_total=4, min_ring_senders=2,
                n_splits=5, within_group=spots[rec_idx] if within else None)
            if not fit.evaluable:
                raise RuntimeError(f"CRC {name}: {fit.abstained_reason}")
            width = stats.t.ppf(.975, fit.n_clusters - 1) * fit.se_state_1sd
            sensitivity.append(dict(inner_um=inner, outer_um=outer, sender_score=score,
                                    within_core=within, bleed_adjusted=adjust, outcome=name,
                                    n=fit.n_eligible, patients=fit.n_clusters, beta=fit.beta_state_1sd,
                                    se=fit.se_state_1sd, low=fit.beta_state_1sd-width,
                                    high=fit.beta_state_1sd+width, p=fit.pval_state))
    pd.DataFrame(sensitivity).to_csv(OUT_DIR / "crc_joint_within_core_sensitivity.csv", index=False)

    # =========================================================================
    # 1. POOLED 35-PATIENT DONOR-CLUSTERED JOINT DECOMPOSITION ACROSS REFERENCES
    # =========================================================================
    joint_csv = OUT_DIR / "crc_codex_35patient_joint_decomposition.csv"
    joint_rows = []
    for state_kind, dc in [("continuous_effector_state", decomp), ("schurch_author_gated_state", decomp_author_gated)]:
        refs = ["stroma_muscle", "myeloid_macrophage", "endothelial", "tumor_epithelial"] if state_kind == "continuous_effector_state" else ["stroma_muscle"]
        for disp_ref in refs:
            for oname, yv in outcomes.items():
                for inc_contact, c_tag in [(True, "collider_free_contact_controlled"), (False, "no_contact_conditioning_bound")]:
                    if inc_contact is False and (state_kind != "continuous_effector_state" or disp_ref != "stroma_muscle"):
                        continue
                    jr = fit_joint_abundance_and_state(
                        dc, yv, X_blind, displaced_reference=disp_ref,
                        min_ring_total=4, min_ring_senders=2,
                        include_contact_controls=inc_contact,
                        nuisance_method="cv_ridge", n_splits=5, seed=0,
                    )
                    t_crit = float(stats.t.ppf(0.975, df=max(jr.n_clusters - 1, 1))) if jr.evaluable else np.nan
                    joint_rows.append({
                        "state_definition": state_kind,
                        "contact_spec": c_tag,
                        "displaced_reference": disp_ref,
                        "outcome": oname,
                        "n_eligible_cells": jr.n_eligible,
                        "n_patient_clusters": jr.n_clusters,
                        "evaluable": jr.evaluable,
                        "beta_state_1sd": round(jr.beta_state_1sd, 4) if jr.evaluable else np.nan,
                        "se_state_1sd": round(jr.se_state_1sd, 4) if jr.evaluable else np.nan,
                        "ci_state_low": round(jr.beta_state_1sd - t_crit * jr.se_state_1sd, 4) if jr.evaluable else np.nan,
                        "ci_state_high": round(jr.beta_state_1sd + t_crit * jr.se_state_1sd, 4) if jr.evaluable else np.nan,
                        "pval_state": jr.pval_state,
                        "beta_abundance_1sd": round(jr.beta_abundance_1sd, 4) if jr.evaluable else np.nan,
                        "se_abundance_1sd": round(jr.se_abundance_1sd, 4) if jr.evaluable else np.nan,
                        "pval_abundance": jr.pval_abundance,
                        "beta_interaction_1sd": round(jr.beta_interaction_1sd, 4) if jr.evaluable else np.nan,
                        "pval_interaction": jr.pval_interaction,
                        "diff_state_minus_abundance": round(jr.diff_state_minus_abundance, 4) if jr.evaluable else np.nan,
                        "se_diff": round(jr.se_diff, 4) if jr.evaluable else np.nan,
                        "pval_diff": jr.pval_diff,
                    })

    df_joint = pd.DataFrame(joint_rows)
    df_joint.to_csv(joint_csv, index=False)
    print(f"Loaded/saved {len(df_joint)} joint decomposition rows.")

    # =========================================================================
    # 2. CROSSED ABLATION ON IDENTICAL COMMON POPULATION (35 PATIENTS)
    # =========================================================================
    common_el = (decomp.n_ring_total >= 4) & (decomp.n_ring_sender >= 2) & np.isfinite(decomp.ring_sender_state)
    c_idx = np.where(common_el)[0]
    pat_c = patients[rec_idx[c_idx]]
    xy_c = decomp.xy_um[c_idx]
    s_col = type_order.index("CD8_T_cell")
    st_col = type_order.index("stroma_muscle")

    H_closed = np.column_stack([X_blind[c_idx], decomp.ring_composition[c_idx], decomp.n_ring_sender[c_idx], decomp.n_contact_sender[c_idx], decomp.contact_sender_state[c_idx]])
    keep_disp = [k for k in range(len(type_order)) if k != st_col]
    H_disp = np.column_stack([X_blind[c_idx], decomp.ring_composition[c_idx][:, [k for k in keep_disp if k != s_col]], decomp.n_contact_sender[c_idx]])

    pos_state = decomp.ring_sender_state[c_idx] - float(np.min(decomp.ring_sender_state[c_idx])) + 0.5
    conflated_exp = decomp.ring_composition[c_idx, s_col] * pos_state

    folds = [(np.flatnonzero(pat_c!=p),np.flatnonzero(pat_c==p)) for p in np.unique(pat_c)]
    prediction = []
    for oname in ("HLA-DR_prot","PD-L1_prot","IDO-1_prot"):
        metrics = heldout_delta_r2(outcomes[oname][c_idx],decomp.ring_sender_state[c_idx],H_closed,folds)
        prediction.append(dict(outcome=oname,n=len(c_idx),heldout_patients=len(folds),**metrics))
    pd.DataFrame(prediction).to_csv(OUT_DIR / "crc_leave_one_patient_out_prediction.csv",index=False)

    ab_rows = []
    for arm_name, exp_v, H_v in [
        ("A1_Conflated_ClosedSimplex", conflated_exp, H_closed),
        ("A2_Abundance_DisplacedStroma", decomp.ring_composition[c_idx, s_col], H_disp),
        ("A4_State_Ring_DonorBuffered_PRIMARY", decomp.ring_sender_state[c_idx], H_closed),
    ]:
        for oname in ["HLA-DR_prot", "PD-L1_prot", "IDO-1_prot", "NC_BLEED_CD8_prot"]:
            yv = outcomes[oname][c_idx]
            sh = fit_sender_state_shift(exp_v, yv, H_v, xy_c, pat_c, 75.0, estimand_name=arm_name, nuisance_method="cv_ridge", n_splits=5)
            ai = fit_trimmed_quantile_aipw(exp_v, yv, H_v, xy_c, pat_c, 75.0, estimand_name=arm_name, nuisance_method="cv_ridge", n_splits=5)
            ab_rows.append({
                "ablation_arm": arm_name, "outcome": oname,
                "dml_evaluable": sh.evaluable, "dml_1sd_effect": round(sh.effect, 4) if sh.evaluable else np.nan,
                "dml_se": round(sh.se, 4) if sh.evaluable else np.nan, "dml_pval": sh.pval,
                "oof_R2_exp_on_H": round(sh.residual_exposure_r2, 4),
                "aipw_evaluable": ai.evaluable, "aipw_effect": round(ai.effect, 4) if ai.evaluable else np.nan,
                "aipw_retained_frac": round(ai.retained_fraction, 4),
                "aipw_abstain": ai.abstained_reason,
            })
    df_ab = pd.DataFrame(ab_rows)
    df_ab.to_csv(OUT_DIR / "crc_codex_35patient_crossed_ablation.csv", index=False)
    print("\n=== 35-PATIENT CRC CODEX CROSSED ABLATION ===")
    print(df_ab.to_string(index=False))

    # =========================================================================
    # 3. PER-PATIENT FOREST PLOT & RANDOM-EFFECTS META-ANALYSIS + CLR vs DII
    # =========================================================================
    pat_group_map = {f"P{int(r.patients):02d}": ("CLR" if int(r.groups) == 1 else "DII") for _, r in df[["patients", "groups"]].drop_duplicates().iterrows()}
    spots_rec = spots[rec_idx]
    pat_rec = patients[rec_idx]

    forest_rows = []
    for p_id in sorted(np.unique(pat_rec)):
        pm = pat_rec == p_id
        pm_el = pm & common_el
        n_p_el = int(np.sum(pm_el))
        n_p_cores = int(len(np.unique(spots_rec[pm_el])))
        if n_p_el < 35:
            forest_rows.append({
                "patient_id": p_id, "immune_group": pat_group_map[p_id],
                "n_eligible_cells": n_p_el, "n_tma_cores": n_p_cores,
                "evaluable_patient": False, "grid_evaluable": False,
                "strip_reason": f"insufficient_finite_receivers:n={n_p_el}",
                "grid_reason": f"insufficient_finite_receivers:n={n_p_el}",
            })
            continue

        # Within-patient spatial blocks across that patient's 4 TMA cores (offsetting core coordinates so cores never collide!)
        p_idx = np.where(pm_el)[0]
        sp_p = spots_rec[p_idx]
        uniq_sp = {s: idx_s for idx_s, s in enumerate(sorted(np.unique(sp_p)))}
        xy_p_off = decomp.xy_um[p_idx].copy()
        for ii, s_val in enumerate(sp_p):
            xy_p_off[ii, 0] += 3000.0 * uniq_sp[s_val]

        H_p = np.column_stack([
            X_blind[p_idx],
            decomp.ring_composition[p_idx],
            decomp.n_ring_sender[p_idx],
            decomp.n_contact_sender[p_idx],
            decomp.contact_sender_state[p_idx],
        ])
        keep_d = [k for k in range(len(type_order)) if k not in (s_col, st_col)]
        H_p_ab = np.column_stack([X_blind[p_idx], decomp.ring_composition[p_idx][:, keep_d], decomp.n_contact_sender[p_idx]])

        row_p = {
            "patient_id": p_id,
            "immune_group": pat_group_map[p_id],
            "n_eligible_cells": n_p_el,
            "n_tma_cores": n_p_cores,
            "evaluable_patient": True,
        }
        for oname in ["HLA-DR_prot", "PD-L1_prot", "IDO-1_prot", "NC_BLEED_CD8_prot"]:
            yv_p = outcomes[oname][p_idx]
            sh_st = fit_sender_state_shift(
                decomp.ring_sender_state[p_idx], yv_p, H_p, xy_p_off, np.repeat(p_id, n_p_el),
                max_exposure_radius_um=75.0, nuisance_method="ridge_fixed10",
                partition_mode="strip_1d", se_mode="single_grid_blocks",
                extra_buffer_um=20.0, block_size_um=180.0, n_splits=3,
            )
            sh_ab = fit_sender_state_shift(
                decomp.ring_composition[p_idx, s_col], yv_p, H_p_ab, xy_p_off, np.repeat(p_id, n_p_el),
                max_exposure_radius_um=75.0, nuisance_method="ridge_fixed10",
                partition_mode="strip_1d", se_mode="single_grid_blocks",
                extra_buffer_um=20.0, block_size_um=180.0, n_splits=3,
            )
            if oname == "IDO-1_prot":
                grid_fit = fit_sender_state_shift(
                    decomp.ring_sender_state[p_idx], yv_p, H_p, xy_p_off, np.repeat(p_id, n_p_el),
                    75.0, nuisance_method="ridge_fixed10", extra_buffer_um=20.0, block_size_um=180.0,
                    n_splits=3, partition_mode="interleaved_2d", se_mode="single_grid_blocks")
                row_p.update(evaluable_patient=sh_st.evaluable, strip_reason=sh_st.abstained_reason,
                             grid_evaluable=grid_fit.evaluable, grid_reason=grid_fit.abstained_reason,
                             strip_df=sh_st.n_clusters-1 if sh_st.evaluable else np.nan)
            row_p[f"{oname}_state_beta"] = sh_st.effect if sh_st.evaluable else np.nan
            row_p[f"{oname}_state_se"] = sh_st.se if sh_st.evaluable else np.nan
            row_p[f"{oname}_abundance_beta"] = sh_ab.effect if sh_ab.evaluable else np.nan
            row_p[f"{oname}_abundance_se"] = sh_ab.se if sh_ab.evaluable else np.nan
        forest_rows.append(row_p)

    df_forest = pd.DataFrame(forest_rows)
    df_forest.to_csv(OUT_DIR / "crc_codex_per_patient_forest.csv", index=False)

    ev_f = df_forest[df_forest["evaluable_patient"]].copy()
    meta_summary = {}
    for oname in ["HLA-DR_prot", "PD-L1_prot", "IDO-1_prot", "NC_BLEED_CD8_prot"]:
        meta_summary[f"{oname}_state"] = dersimonian_laird(ev_f[f"{oname}_state_beta"].to_numpy(), ev_f[f"{oname}_state_se"].to_numpy())
        meta_summary[f"{oname}_abundance"] = dersimonian_laird(ev_f[f"{oname}_abundance_beta"].to_numpy(), ev_f[f"{oname}_abundance_se"].to_numpy())
        b_arr = ev_f[f"{oname}_state_beta"].dropna().to_numpy()
        meta_summary[f"{oname}_state"]["frac_patients_positive"] = round(float(np.mean(b_arr > 0)), 4) if len(b_arr) else np.nan
        meta_summary[f"{oname}_state"]["sign_test_binom_pval"] = float(stats.binomtest(int(np.sum(b_arr > 0)), len(b_arr), 0.5).pvalue) if len(b_arr) else np.nan

        for kind in ("state", "abundance"):
            key = f"{oname}_{kind}"
            meta_summary[key + "_hksj_sensitivity"] = hksj_random_effects(
                ev_f[key + "_beta"].to_numpy(), ev_f[key + "_se"].to_numpy())
    ido = "IDO-1_prot_state"
    scales = np.array([np.std(decomp.ring_sender_state[common_el & (pat_rec == p)], ddof=1)
                       for p in ev_f.patient_id])
    common_scale = np.std(decomp.ring_sender_state[common_el], ddof=1) / scales
    donor_rows = []
    pooled_sd = np.std(decomp.ring_sender_state[common_el],ddof=1)
    for _, pt in df_forest.iterrows():
        p = pt.patient_id
        all_cells = patients == p
        eligible = common_el & (pat_rec == p)
        sd = np.std(decomp.ring_sender_state[eligible],ddof=1)
        b, se = pt[ido+"_beta"], pt[ido+"_se"]
        donor_rows.append(dict(patient_id=p, immune_group=pt.immune_group,
            n_tma_cores_total=len(np.unique(spots[all_cells])), n_qc_cells_total=all_cells.sum(),
            n_pure_tumor_cells=np.sum(all_cells & (ctypes=="tumor_epithelial")),
            n_cd8_t_cells=np.sum(all_cells & is_cd8), n_ring_eligible_receivers=eligible.sum(),
            individual_fit_evaluable=pt.evaluable_patient,
            exclusion_or_status_reason="evaluable_individual_donor_fit" if pt.evaluable_patient else pt.strip_reason,
            donor_state_exposure_sd=sd, pooled_state_exposure_sd=pooled_sd,
            donor_ido1_outcome_sd=np.std(outcomes["IDO-1_prot"][eligible],ddof=1),
            ido1_within_donor_exp_sd_beta=b,ido1_within_donor_exp_sd_se=se,
            ido1_common_pooled_exp_sd_beta=b*pooled_sd/sd,ido1_common_pooled_exp_sd_se=se*pooled_sd/sd))
    pd.DataFrame(donor_rows).to_csv(OUT_DIR / "crc_35donor_evaluability_and_scale_audit.csv",index=False)
    meta_summary["IDO-1_prot_state_common_pooled_sd_hksj"] = hksj_random_effects(
        ev_f[ido+"_beta"].to_numpy()*common_scale, ev_f[ido+"_se"].to_numpy()*common_scale)
    failures = df_forest[~df_forest.evaluable_patient]
    meta_summary["non_evaluable_12_donors_summary"] = dict(
        n_non_evaluable_donors=len(failures), by_immune_group=failures.immune_group.value_counts().to_dict(),
        reasons=failures.strip_reason.str.split(":").str[0].value_counts().to_dict(),
        total_ring_eligible_receivers_non_evaluable=int(failures.n_eligible_cells.sum()))
    # =========================================================================
    # 4. 140-CORE REGION-PRIORITIZATION REVERSAL ACROSS PATIENTS
    # =========================================================================
    core_df = pd.DataFrame({
        "spot": spots_rec[c_idx],
        "patient_id": pat_c,
        "immune_group": [pat_group_map[p] for p in pat_c],
        "cd8_frac": decomp.ring_composition[c_idx, s_col],
        "cd8_state": decomp.ring_sender_state[c_idx],
        "hladr": outcomes["HLA-DR_prot"][c_idx],
        "pdl1": outcomes["PD-L1_prot"][c_idx],
        "ido1": outcomes["IDO-1_prot"][c_idx],
    })
    core_agg = core_df.groupby(["spot", "patient_id", "immune_group"]).agg(
        n_cells=("hladr", "size"),
        mean_cd8_frac=("cd8_frac", "mean"),
        mean_cd8_state=("cd8_state", "mean"),
        mean_hladr=("hladr", "mean"),
        mean_pdl1=("pdl1", "mean"),
        mean_ido1=("ido1", "mean"),
    ).reset_index()
    core_agg = core_agg[core_agg["n_cells"] >= 15].reset_index(drop=True)
    core_agg["mean_ifng_triad"] = (core_agg["mean_hladr"] + core_agg["mean_pdl1"] + core_agg["mean_ido1"]) / 3.0
    core_agg.to_csv(OUT_DIR / "crc_codex_140core_prioritization.csv", index=False)

    ab_sd = float(core_agg["mean_cd8_frac"].std(ddof=1))
    st_sd = float(core_agg["mean_cd8_state"].std(ddof=1))
    n_m, n_win_hladr, n_win_triad, n_rev = 0, 0, 0, 0
    ca_ab = core_agg["mean_cd8_frac"].to_numpy()
    ca_st = core_agg["mean_cd8_state"].to_numpy()
    ca_hl = core_agg["mean_hladr"].to_numpy()
    ca_tr = core_agg["mean_ifng_triad"].to_numpy()
    ca_pt = core_agg["patient_id"].to_numpy()

    for i in range(len(core_agg)):
        for j in range(i + 1, len(core_agg)):
            if ca_pt[i] == ca_pt[j]:
                continue  # strictly cross-patient pairs!
            if abs(ca_ab[i] - ca_ab[j]) <= 0.25 * ab_sd and abs(ca_st[i] - ca_st[j]) >= 0.75 * st_sd:
                hi, lo = (i, j) if ca_st[i] > ca_st[j] else (j, i)
                n_m += 1
                if ca_hl[hi] > ca_hl[lo]:
                    n_win_hladr += 1
                if ca_tr[hi] > ca_tr[lo]:
                    n_win_triad += 1
                if ca_ab[hi] < ca_ab[lo] and ca_tr[hi] > ca_tr[lo]:
                    n_rev += 1

    meta_summary["cross_patient_core_prioritization"] = {
        "n_evaluable_cores": int(len(core_agg)),
        "n_cross_patient_abundance_matched_pairs": n_m,
        "frac_higher_state_higher_hladr": round(n_win_hladr / max(n_m, 1), 4),
        "frac_higher_state_higher_ifng_triad": round(n_win_triad / max(n_m, 1), 4),
        "spearman_state_ifng_triad": round(float(stats.spearmanr(ca_st, ca_tr).statistic), 4),
        "spearman_abundance_ifng_triad": round(float(stats.spearmanr(ca_ab, ca_tr).statistic), 4),
    }

    with open(OUT_DIR / "crc_codex_meta_and_prioritization.json", "w") as f:
        json.dump(meta_summary, f, indent=2)

    print("\n=== 35-PATIENT META-ANALYSIS & CROSS-PATIENT CORE PRIORITIZATION ===")
    print(json.dumps(meta_summary, indent=2))


if __name__ == "__main__":
    main()
