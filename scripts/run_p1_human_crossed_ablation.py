#!/usr/bin/env python3
"""P1 Human Co-Assay Flagship Analysis: Crossed Common-Population Decomposition,
Spatially Buffered Inference, Bleed Sensitivity, and Region-Prioritization Reversal
across Xenium RCC (453,618 cells) and CosMx Breast (83,564 cells).

Implements the crossed common-population methodology:
1. Identical common receiver population for crossed factor-by-factor ablation:
   (Conflated Total vs Abundance vs Within-Sender State) x (Disk 0-75 vs Ring 15-75)
   x (Collider-free contact-controlled vs Contact-free restricted)
   x (Exposure/outcome-blind baseline covariates vs +Contemporaneous RNA PCs)
   x (Spatially buffered 200-um purged DML/AIPW vs Unbuffered vs Standardized Regression).
2. Simultaneous Joint Abundance + State + Interaction estimation with full 3x3 spatially-clustered
   covariance and direct Wald test of (beta_state_1SD - beta_abundance_1SD).
3. Orthogonal protein + RNA confirmation (HLA-DR protein & HLA-DRA RNA) alongside lineage-negative
   bleed channels (CD3E, CD45, CD8A proteins on PanCK+ tumor epithelium) + bleed breakdown sensitivity.
4. Region-Prioritization Reversal across 250-um tumor regions & spatially buffered held-out prediction.
5. Independent cross-platform replication on CosMx Breast (83,564 cells, 0.120280519 um/px, FOV-edge audited).
"""
from __future__ import annotations
import os, sys, json, time
from pathlib import Path
import analysis_paths as paths

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-spatialcausal")
os.environ.setdefault("TMPDIR", os.environ.get("SPATIALCAUSAL_CACHE", "/tmp"))

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
PKG_DIR = PAPER_DIR / "package"
OLD_PRELIM = paths.PRELIM

# Insert SpatialCausal 2.0 FIRST so `import spatialcausal` loads v2.0!
sys.path.insert(0, str(PKG_DIR))

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from spatialcausal import (
    assign_spatial_blocks,
    build_buffered_spatial_cv,
    build_neighborhood_decomposition,
    fit_sender_state_shift,
    fit_trimmed_quantile_aipw,
    fit_joint_abundance_and_state,
)

OUT_DIR = paths.ANALYSES / "p1_human_tumors"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_xenium_rcc_clean():
    """Load Xenium RCC QC-passing cells, annotations, proteins, and selected RNA without legacy global state."""
    sys.path.append(str(OLD_PRELIM))
    import common  # legacy data reader only
    import phase2_exposure_effect as p2

    bundle, annotations, protein_idx = p2.load_phase1()
    spatial_um = bundle["spatial"].astype(np.float32)
    pcs = bundle["pcs"].astype(np.float32)
    protein_log = bundle["protein_log"].astype(np.float32)
    cell_types = bundle["cell_types"].astype(str)
    qc_mask = bundle["qc_mask"].astype(bool)

    rna_wanted = ["GZMB", "GZMA", "PRF1", "CCL5", "HLA-DRA", "HLA-DRB1", "CXCL9", "CXCL10", "CD8A", "CD3E", "EPCAM", "KRT8", "KRT18"]
    counts_all, names = common.read_matrix(common.GENES_H5AD, rna_wanted, matrix_key="raw/X")
    gene_obs = common.read_obs_frame(common.GENES_H5AD)
    totals = gene_obs["transcript_counts"].to_numpy(dtype=np.float32)
    rna_log_all = common.log_normalize_counts(counts_all, totals)[qc_mask].astype(np.float32)
    rna_dict = {g: rna_log_all[:, j] for j, g in enumerate(names)}

    return {
        "annotations": annotations,
        "xy_um": spatial_um,
        "pcs": pcs,
        "protein_log": protein_log,
        "protein_idx": protein_idx,
        "cell_types": cell_types,
        "rna": rna_dict,
        "type_order": [t for t in common.TYPE_ORDER],
    }


def run_xenium_rcc(ablation_only=False, sensitivity_only=False):
    t0 = time.time()
    d = load_xenium_rcc_clean()
    xy = d["xy_um"]
    ctypes = d["cell_types"]
    p_log = d["protein_log"]
    p_idx = d["protein_idx"]
    rna = d["rna"]
    ann = d["annotations"]
    type_order = d["type_order"]

    n_all = len(ctypes)
    sample_id = np.repeat("xenium_rcc_donor1", n_all)

    # 1. Define CD8 T-cell sender lineage INDEPENDENTLY of cytotoxic effector mark!
    # Lineage: annotated T_cell with positive CD8A (RNA or protein above T-cell median/detection), plus sensitivity on ALL T_cells!
    is_tcell = ctypes == "T_cell"
    cd8_prot = p_log[:, p_idx["CD8A"]]
    cd8_rna = rna["CD8A"]
    is_cd8_tcell = is_tcell & ((cd8_rna > 0) | (cd8_prot > float(np.quantile(cd8_prot[is_tcell], 0.25))))

    # Cytotoxic effector state mark standardized within the sender pool (GranzymeB protein + GZMB/PRF1/GZMA/CCL5 RNA; NO CD8A in state!)
    def z_pool(arr, mask):
        mu = float(np.mean(arr[mask]))
        sd = float(np.std(arr[mask])) + 1e-6
        return ((arr - mu) / sd).astype(np.float32)

    eff_mark_cd8 = (
        0.35 * z_pool(p_log[:, p_idx["GranzymeB"]], is_cd8_tcell)
        + 0.25 * z_pool(rna["GZMB"], is_cd8_tcell)
        + 0.20 * z_pool(rna["PRF1"], is_cd8_tcell)
        + 0.10 * z_pool(rna["GZMA"], is_cd8_tcell)
        + 0.10 * z_pool(rna["CCL5"], is_cd8_tcell)
    )
    eff_mark_allt = (
        0.35 * z_pool(p_log[:, p_idx["GranzymeB"]], is_tcell)
        + 0.25 * z_pool(rna["GZMB"], is_tcell)
        + 0.20 * z_pool(rna["PRF1"], is_tcell)
        + 0.10 * z_pool(rna["GZMA"], is_tcell)
        + 0.10 * z_pool(rna["CCL5"], is_tcell)
    )

    rec_mask = ctypes == "tumor_epithelial"
    rec_idx = np.where(rec_mask)[0]
    print(f"Xenium RCC: {n_all} cells, {len(rec_idx)} tumor_epithelial receivers, {int(np.sum(is_cd8_tcell))} CD8 T senders ({int(np.sum(is_tcell))} total T).")

    # Build BOTH Disk (0, 75] and Paracrine Ring (15, 75] decompositions on identical receiver_mask!
    # Put CD8_T and nonCD8_T explicitly in type_order so CD4/CD8 replacement is separated cleanly!
    fine_types = np.where(is_cd8_tcell, "CD8_T_cell", np.where(is_tcell, "other_T_cell", ctypes))
    fine_type_order = ["tumor_epithelial", "CD8_T_cell", "other_T_cell", "myeloid_macrophage", "endothelial", "stromal_fibroblast", "B_cell", "plasma", "other_ambiguous"]

    decomp_ring = build_neighborhood_decomposition(
        xy, sample_id, fine_types, eff_mark_cd8, rec_mask,
        sender_type="CD8_T_cell", type_order=fine_type_order, r_inner_um=15.0, r_outer_um=75.0,
    )
    decomp_disk = build_neighborhood_decomposition(
        xy, sample_id, fine_types, eff_mark_cd8, rec_mask,
        sender_type="CD8_T_cell", type_order=fine_type_order, r_inner_um=0.0, r_outer_um=75.0,
    )
    decomp_allt_ring = build_neighborhood_decomposition(
        xy, sample_id, ctypes, eff_mark_allt, rec_mask,
        sender_type="T_cell", type_order=type_order, r_inner_um=15.0, r_outer_um=75.0,
    )

    # Exposure- and outcome-BLIND baseline covariates (morphology + capture + segmentation method ONLY — NO contemporaneous RNA PCs or 75um niche!)
    seg_dummies = pd.get_dummies(ann.iloc[rec_idx]["segmentation_method"].astype(str), drop_first=True).to_numpy(dtype=np.float64)
    X_blind_base = np.column_stack([
        np.log1p(np.maximum(ann.iloc[rec_idx]["cell_area"].to_numpy(dtype=np.float64), 1.0)),
        np.log1p(np.maximum(ann.iloc[rec_idx]["nucleus_area"].to_numpy(dtype=np.float64), 1.0)),
        np.log1p(np.maximum(ann.iloc[rec_idx]["transcript_counts"].to_numpy(dtype=np.float64), 1.0)),
        seg_dummies,
    ])
    # Sensitivity baseline adding contemporaneous 20 RNA PCs
    X_plus_pcs = np.hstack([X_blind_base, d["pcs"][rec_idx].astype(np.float64)])

    outcomes = {
        "HLA-DR_prot": p_log[rec_idx, p_idx["HLA-DR"]].astype(np.float64),
        "HLA-DRA_rna": rna["HLA-DRA"][rec_idx].astype(np.float64),
        "CXCL9_rna": rna["CXCL9"][rec_idx].astype(np.float64),
        "CXCL10_rna": rna["CXCL10"][rec_idx].astype(np.float64),
        "PCNA_prot": p_log[rec_idx, p_idx["PCNA"]].astype(np.float64),
        "Ki-67_prot": p_log[rec_idx, p_idx["Ki-67"]].astype(np.float64),
        "NC_BLEED_CD3E_prot": p_log[rec_idx, p_idx["CD3E"]].astype(np.float64),
        "NC_BLEED_CD45_prot": p_log[rec_idx, p_idx["CD45"]].astype(np.float64),
        "NC_BLEED_CD8A_prot": p_log[rec_idx, p_idx["CD8A"]].astype(np.float64),
        "E-Cadherin_prot": p_log[rec_idx, p_idx["E-Cadherin"]].astype(np.float64),
    }

    # =========================================================================
    # 1. CROSSED COMMON-POPULATION ABLATION (Identical receivers across core comparisons!)
    # =========================================================================
    common_elig = (decomp_ring.n_ring_total >= 5) & (decomp_ring.n_ring_sender >= 2) & np.isfinite(decomp_ring.ring_sender_state)
    common_no_contact = common_elig & (decomp_ring.n_contact_sender == 0)
    print(f"Common ring-eligible tumor receivers: {int(np.sum(common_elig))} (contact-free subset: {int(np.sum(common_no_contact))}).")

    # Covariate matrices for common_elig:
    # Closed composition (for conditional state & conflated tests)
    H_ring_closed_blind = np.hstack([
        X_blind_base, decomp_ring.ring_composition,
        decomp_ring.n_ring_sender[:, None], decomp_ring.n_contact_sender[:, None], decomp_ring.contact_sender_state[:, None],
    ])
    H_disk_closed_blind = np.hstack([
        X_blind_base, decomp_disk.ring_composition, decomp_disk.n_ring_sender[:, None],
    ])
    H_ring_closed_pcs = np.hstack([
        X_plus_pcs, decomp_ring.ring_composition,
        decomp_ring.n_ring_sender[:, None], decomp_ring.n_contact_sender[:, None], decomp_ring.contact_sender_state[:, None],
    ])
    # Open composition (dropping CD8_T_cell and endothelial for Abundance test)
    s_col = fine_type_order.index("CD8_T_cell")
    endo_col = fine_type_order.index("endothelial")
    keep_open = [j for j in range(len(fine_type_order)) if j not in (s_col, endo_col)]
    H_ring_open_blind = np.hstack([
        X_blind_base, decomp_ring.ring_composition[:, keep_open],
        decomp_ring.n_contact_sender[:, None], decomp_ring.contact_sender_state[:, None],
    ])

    # Paper-1-style binary CD8-active indicator on common_elig
    pos_eff = (eff_mark_cd8 > float(np.quantile(eff_mark_cd8[is_cd8_tcell], 0.50))).astype(np.float32)
    decomp_disk_bin = build_neighborhood_decomposition(
        xy, sample_id, fine_types, pos_eff, rec_mask,
        sender_type="CD8_T_cell", type_order=fine_type_order, r_inner_um=0.0, r_outer_um=75.0,
    )

    ablation_specs = [
        ("A1_Conflated_Disk_ClosedL", decomp_disk_bin.ring_total_conflated, H_disk_closed_blind, common_elig, "cv_ridge"),
        ("A2_Abundance_Ring_DispEndo_BlindL", decomp_ring.ring_composition[:, s_col], H_ring_open_blind, common_elig, "cv_ridge"),
        ("A3_State_Disk_ClosedBlindL", decomp_disk.ring_sender_state, H_disk_closed_blind, common_elig, "cv_ridge"),
        ("A4_State_Ring_ColliderFree_ClosedBlindL_PRIMARY", decomp_ring.ring_sender_state, H_ring_closed_blind, common_elig, "cv_ridge"),
        ("A5_State_Ring_SingleFit_MatchedRidge", decomp_ring.ring_sender_state, H_ring_closed_blind, common_elig, "matched_ridge"),
        ("A6_State_Ring_PlusContempPCs_Sensitivity", decomp_ring.ring_sender_state, H_ring_closed_pcs, common_elig, "cv_ridge"),
        ("A7_State_Ring_NoContactSubset_Restricted", decomp_ring.ring_sender_state, H_ring_closed_blind[:, :-2], common_no_contact, "cv_ridge"),
    ]

    # Exposure-origin sensitivity on identical receivers and disk covariates.
    continuous = decomp_disk.ring_sender_state
    share = decomp_disk.ring_composition[:, s_col]
    coding = []
    for label, exp in [("binary", decomp_disk_bin.ring_total_conflated),
                       ("continuous_min_zero", (continuous - np.nanmin(eff_mark_cd8[is_cd8_tcell])) * share),
                       ("continuous_plus_one", (continuous + 1) * share)]:
        result = fit_trimmed_quantile_aipw(exp[common_elig], outcomes["HLA-DR_prot"][common_elig],
                        H_disk_closed_blind[common_elig], decomp_ring.xy_um[common_elig],
                        decomp_ring.sample_id[common_elig], 75.0)
        coding.append(dict(coding=label, retained=result.retained_fraction, evaluable=result.evaluable))
    pd.DataFrame(coding).to_csv(OUT_DIR / "xenium_disk_mark_coding.csv", index=False)
    rna_only = sum(w*z_pool(rna[g], is_cd8_tcell) for g,w in
                   [("GZMB",.25),("PRF1",.20),("GZMA",.10),("CCL5",.10)]) / .65
    rows = []
    for inner,outer in [(15.,75.),(30.,100.)]:
        dc = build_neighborhood_decomposition(xy,sample_id,fine_types,rna_only,rec_mask,
                                                "CD8_T_cell",fine_type_order,inner,outer)
        H = np.column_stack([X_blind_base,dc.ring_composition,dc.n_ring_sender,dc.n_contact_sender,
                             dc.contact_sender_state] + [outcomes[k] for k in
                             ("NC_BLEED_CD3E_prot","NC_BLEED_CD8A_prot","NC_BLEED_CD45_prot")])
        ok = (dc.n_ring_total>=5) & (dc.n_ring_sender>=2)
        result = fit_sender_state_shift(dc.ring_sender_state[ok],outcomes["HLA-DR_prot"][ok],H[ok],
                                        dc.xy_um[ok],dc.sample_id[ok],outer)
        rows.append(dict(inner_um=inner,outer_um=outer,n=result.n_eligible,beta=result.effect,
                         se=result.se,p=result.pval))
    pd.DataFrame(rows).to_csv(OUT_DIR / "xenium_rna_sender_receiver_bleed.csv",index=False)
    if sensitivity_only:
        return

    abl_rows = []
    for spec_name, exp_vec, H_mat, mask_use, meth in ablation_specs:
        for oname in ["HLA-DR_prot", "HLA-DRA_rna", "CXCL9_rna", "CXCL10_rna", "PCNA_prot", "NC_BLEED_CD3E_prot", "NC_BLEED_CD8A_prot", "E-Cadherin_prot"]:
            sh = fit_sender_state_shift(
                exp_vec[mask_use], outcomes[oname][mask_use], H_mat[mask_use],
                decomp_ring.xy_um[mask_use], decomp_ring.sample_id[mask_use],
                max_exposure_radius_um=75.0, estimand_name=spec_name, nuisance_method=meth,
                extra_buffer_um=50.0, block_size_um=500.0, n_splits=4,
            )
            qa = fit_trimmed_quantile_aipw(
                exp_vec[mask_use], outcomes[oname][mask_use], H_mat[mask_use],
                decomp_ring.xy_um[mask_use], decomp_ring.sample_id[mask_use],
                max_exposure_radius_um=75.0, estimand_name=spec_name, nuisance_method="cv_ridge",
                extra_buffer_um=50.0, block_size_um=500.0, n_splits=4,
            )
            abl_rows.append({
                "ablation_arm": spec_name,
                "outcome": oname,
                "n_receivers": int(np.sum(mask_use)),
                "n_complete_cases": sh.n_eligible, "effective_clusters": sh.n_clusters,
                "shift_estimator": meth, "aipw_nuisance": "cv_ridge",
                "in_sample_R2_exp_on_H": sh.residual_exposure_r2 if meth=="matched_ridge" else np.nan,
                "dml_evaluable": sh.evaluable,
                "dml_abstain": sh.abstained_reason,
                "dml_1sd_effect": round(sh.effect, 4) if sh.evaluable else np.nan,
                "dml_se": round(sh.se, 4) if sh.evaluable else np.nan,
                "dml_ci_low": round(sh.ci_low, 4) if sh.evaluable else np.nan,
                "dml_ci_high": round(sh.ci_high, 4) if sh.evaluable else np.nan,
                "dml_pval": sh.pval if sh.evaluable else np.nan,
                "oof_R2_exp_on_H": round(sh.residual_exposure_r2, 4) if np.isfinite(sh.residual_exposure_r2) and meth != "matched_ridge" else np.nan,
                "aipw_evaluable": qa.evaluable,
                "aipw_abstain": qa.abstained_reason,
                "aipw_effect": round(qa.effect, 4) if qa.evaluable else np.nan,
                "aipw_se": round(qa.se, 4) if qa.evaluable else np.nan,
                "aipw_retained_frac": round(qa.retained_fraction, 4),
                "aipw_ess_low": round(qa.kish_ess_low, 1),
                "aipw_ess_high": round(qa.kish_ess_high, 1),
                "aipw_max_weight": round(qa.max_ipw_weight, 2) if np.isfinite(qa.max_ipw_weight) else np.nan,
                "aipw_smd_ipw": round(qa.max_abs_smd_ipw, 4) if np.isfinite(qa.max_abs_smd_ipw) else np.nan,
            })

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(OUT_DIR / "xenium_rcc_crossed_ablation.csv", index=False)

    if ablation_only:
        return

    # =========================================================================
    # 2. JOINT ABUNDANCE-VS-STATE DECOMPOSITION ACROSS DISPLACED REFERENCES & BROADER T-CELL SENSITIVITY
    # =========================================================================
    joint_rows = []
    for disp_ref in ["endothelial", "stromal_fibroblast", "myeloid_macrophage", "tumor_epithelial", "other_T_cell"]:
        for oname in outcomes:
            jr = fit_joint_abundance_and_state(
                decomp_ring, outcomes[oname], X_blind_base, displaced_reference=disp_ref,
                min_ring_total=5, min_ring_senders=2, include_contact_controls=True, nuisance_method="cv_ridge",
            )
            joint_rows.append({
                "cohort": "Xenium_RCC_CD8_senders",
                "displaced_reference": disp_ref,
                "outcome": oname,
                "n_eligible": jr.n_eligible,
                "n_clusters": jr.n_clusters,
                "beta_state_1sd": round(jr.beta_state_1sd, 4),
                "se_state_1sd": round(jr.se_state_1sd, 4),
                "pval_state": jr.pval_state,
                "beta_abundance_1sd": round(jr.beta_abundance_1sd, 4),
                "se_abundance_1sd": round(jr.se_abundance_1sd, 4),
                "pval_abundance": jr.pval_abundance,
                "beta_interaction_1sd": round(jr.beta_interaction_1sd, 4),
                "pval_interaction": jr.pval_interaction,
                "diff_state_minus_abundance": round(jr.diff_state_minus_abundance, 4),
                "se_diff": round(jr.se_diff, 4),
                "pval_diff": jr.pval_diff,
            })

    # Also broader T-cell pool sensitivity
    jr_allt = fit_joint_abundance_and_state(
        decomp_allt_ring, outcomes["HLA-DR_prot"], X_blind_base, displaced_reference="endothelial",
        min_ring_total=5, min_ring_senders=2, include_contact_controls=True, nuisance_method="cv_ridge",
    )
    joint_rows.append({
        "cohort": "Xenium_RCC_AllT_sensitivity", "displaced_reference": "endothelial", "outcome": "HLA-DR_prot",
        "n_eligible": jr_allt.n_eligible, "n_clusters": jr_allt.n_clusters,
        "beta_state_1sd": round(jr_allt.beta_state_1sd, 4), "se_state_1sd": round(jr_allt.se_state_1sd, 4), "pval_state": jr_allt.pval_state,
        "beta_abundance_1sd": round(jr_allt.beta_abundance_1sd, 4), "se_abundance_1sd": round(jr_allt.se_abundance_1sd, 4), "pval_abundance": jr_allt.pval_abundance,
        "beta_interaction_1sd": round(jr_allt.beta_interaction_1sd, 4), "pval_interaction": jr_allt.pval_interaction,
        "diff_state_minus_abundance": round(jr_allt.diff_state_minus_abundance, 4), "se_diff": round(jr_allt.se_diff, 4), "pval_diff": jr_allt.pval_diff,
    })

    df_joint = pd.DataFrame(joint_rows)
    df_joint.to_csv(OUT_DIR / "xenium_rcc_joint_decomposition.csv", index=False)

    # =========================================================================
    # 3. REGION-PRIORITIZATION REVERSAL (250-um tumor regions)
    # =========================================================================
    reg_250 = assign_spatial_blocks(decomp_ring.xy_um[common_elig], decomp_ring.sample_id[common_elig], block_size_um=250.0)
    df_reg_cells = pd.DataFrame({
        "region": reg_250,
        "pi_cd8": decomp_ring.ring_composition[common_elig, s_col],
        "state_cd8": decomp_ring.ring_sender_state[common_elig],
        "hladr_prot": outcomes["HLA-DR_prot"][common_elig],
        "hladra_rna": outcomes["HLA-DRA_rna"][common_elig],
        "cxcl9_rna": outcomes["CXCL9_rna"][common_elig],
    })
    reg_sum = df_reg_cells.groupby("region").filter(lambda g: len(g) >= 25).groupby("region").mean().reset_index()
    # Among region pairs matched on CD8 abundance (|delta pi_cd8| <= 0.015) but differing in CD8 state (|delta state| >= 0.35),
    # how often does higher CD8 effector state align with higher epithelial HLA-DR protein AND HLA-DRA RNA, reversing abundance order?
    n_matched_pairs = 0
    n_state_wins_prot = 0
    n_state_wins_both = 0
    n_abundance_reversal = 0
    pi_v = reg_sum["pi_cd8"].to_numpy()
    st_v = reg_sum["state_cd8"].to_numpy()
    pr_v = reg_sum["hladr_prot"].to_numpy()
    rn_v = reg_sum["hladra_rna"].to_numpy()
    for i in range(len(reg_sum)):
        for j in range(i + 1, len(reg_sum)):
            if abs(pi_v[i] - pi_v[j]) <= 0.015 and abs(st_v[i] - st_v[j]) >= 0.35:
                n_matched_pairs += 1
                hi_s, lo_s = (i, j) if st_v[i] > st_v[j] else (j, i)
                if pr_v[hi_s] > pr_v[lo_s]:
                    n_state_wins_prot += 1
                    if rn_v[hi_s] > rn_v[lo_s]:
                        n_state_wins_both += 1
                    if pi_v[hi_s] < pi_v[lo_s]:
                        n_abundance_reversal += 1
    reg_sum.to_csv(OUT_DIR / "xenium_rcc_250um_regions.csv", index=False)
    rev_stats = {
        "n_250um_regions": len(reg_sum),
        "region_partial_spearman_state_hladr_given_abundance": round(float(
            stats.spearmanr(
                st_v - Ridge(alpha=1.0).fit(pi_v[:, None], st_v).predict(pi_v[:, None]),
                pr_v - Ridge(alpha=1.0).fit(pi_v[:, None], pr_v).predict(pi_v[:, None]),
            ).statistic
        ), 4),
        "region_spearman_abundance_hladr": round(float(stats.spearmanr(pi_v, pr_v).statistic), 4),
        "n_abundance_matched_divergent_state_pairs": n_matched_pairs,
        "frac_higher_state_higher_hladr_prot": round(n_state_wins_prot / max(n_matched_pairs, 1), 4),
        "frac_higher_state_higher_both_prot_and_rna": round(n_state_wins_both / max(n_matched_pairs, 1), 4),
        "frac_strict_abundance_ranking_reversed_by_state": round(n_abundance_reversal / max(n_matched_pairs, 1), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_DIR / "xenium_rcc_region_prioritization.json", "w") as f:
        json.dump(rev_stats, f, indent=2)

    print("\n=== XENIUM RCC CROSSED ABLATION (HLA-DR_prot & NC_BLEED_CD8A_prot) ===")
    print(df_abl[df_abl["outcome"].isin(["HLA-DR_prot", "HLA-DRA_rna", "NC_BLEED_CD8A_prot"])][
        ["ablation_arm", "outcome", "dml_evaluable", "dml_1sd_effect", "dml_se", "oof_R2_exp_on_H", "aipw_evaluable", "aipw_effect", "aipw_retained_frac", "aipw_smd_ipw"]
    ].to_string(index=False))

    print("\n=== XENIUM RCC JOINT ABUNDANCE vs STATE DECOMPOSITION (HLA-DR_prot & HLA-DRA_rna across references) ===")
    print(df_joint[df_joint["outcome"].isin(["HLA-DR_prot", "HLA-DRA_rna", "CXCL9_rna", "NC_BLEED_CD3E_prot", "NC_BLEED_CD8A_prot"])].to_string(index=False))

    print("\n=== XENIUM RCC 250-UM REGION PRIORITIZATION REVERSAL ===")
    print(json.dumps(rev_stats, indent=2))


def run_cosmx_breast(sensitivity_only=False):
    """Independent cross-platform human tumor replication on CosMx Breast (83,564 cells, 0.120280519 um/px)."""
    t0 = time.time()
    sys.path.append(str(OLD_PRELIM))
    import phase20_crossplatform_v7 as p20

    cosmx = p20.load_cosmx()
    ctypes_raw, _, _, _ = p20.annotate_cells(cosmx)
    # Verified physical conversion: 0.120280519 um per global pixel!
    UM_PER_PX = 0.120280519
    xy_um = cosmx.spatial.astype(np.float32) * UM_PER_PX
    ctypes = np.asarray(ctypes_raw, dtype=str)
    n_all = len(ctypes)
    sample_id = np.repeat("cosmx_breast_donor1", n_all)

    # Audit FOV edge distance: flag cells within 15 um of their FOV bounding box so truncated rings cannot bias state!
    fov = cosmx.obs["fov"].to_numpy()
    not_fov_edge = np.ones(n_all, dtype=bool)
    for fv in np.unique(fov):
        fm = fov == fv
        fx, fy = xy_um[fm, 0], xy_um[fm, 1]
        in_interior = (fx > np.min(fx) + 15.0) & (fx < np.max(fx) - 15.0) & (fy > np.min(fy) + 15.0) & (fy < np.max(fy) - 15.0)
        not_fov_edge[fm] = in_interior

    p_names = list(cosmx.protein_names)
    p_log = cosmx.protein_log.astype(np.float32)
    p_map = {n: i for i, n in enumerate(p_names)}

    # Load GZMB, PRF1, CCL5, IFNG, HLA-DRA, CXCL9, CXCL10, IFNGR1, IFNGR2 RNA from cosmx h5ad!
    h5_cosmx = paths.DATA / "cosmx_breast_compact.h5ad"
    want_genes = ["GZMB", "GZMA", "PRF1", "CCL5", "IFNG", "HLA-DRA", "HLA-DRB1", "CXCL9", "CXCL10", "IFNGR1", "IFNGR2", "CD8A", "CD3E"]
    rna_df = p20.read_csr_columns(h5_cosmx, "X", want_genes)
    tots_col = next((c for c in cosmx.obs.columns if "ncount" in c.lower() or "total" in c.lower()), None)
    tots = cosmx.obs[tots_col].to_numpy(dtype=np.float32) if tots_col else np.ones(n_all, dtype=np.float32) * 1000.0
    # Check if rna_df values are raw counts vs already log-normalized
    max_val = float(rna_df.to_numpy().max()) if rna_df.shape[1] else 0.0
    if max_val > 25.0:
        sc_f = np.divide(1e3, np.maximum(tots, 1.0))
        rna_c = {g: np.log1p(rna_df[g].to_numpy(dtype=np.float32) * sc_f) for g in rna_df.columns}
    else:
        rna_c = {g: rna_df[g].to_numpy(dtype=np.float32) for g in rna_df.columns}

    t_types = [t for t in np.unique(ctypes) if "T" in t or "lymph" in t.lower() or "immune" in t.lower()]
    print("CosMx cell types:", pd.Series(ctypes).value_counts().to_dict(), "Proteins:", p_names, "RNA cols:", list(rna_c.keys()))
    sender_type_c = "T_cell" if "T_cell" in ctypes else t_types[0]
    is_snd = ctypes == sender_type_c

    def z_c(arr):
        return ((arr - float(np.mean(arr[is_snd]))) / (float(np.std(arr[is_snd])) + 1e-6)).astype(np.float32)

    gzmb_p_key = next((k for k in p_map if "gzmb" in k.lower() or "granzyme" in k.lower() or "gzma" in k.lower()), None)
    pd1_p_key = next((k for k in p_map if "pd-1" in k.lower() or "pd1" in k.lower()), None)
    hladr_p_key = next((k for k in p_map if "hla-dr" in k.lower() or "hladr" in k.lower()), None)
    cd3_p_key = next((k for k in p_map if k.lower() in ("cd3", "cd3e", "cd8")), None)
    cd45_p_key = next((k for k in p_map if "cd45" in k.lower()), None)

    parts_eff = []
    if gzmb_p_key:
        parts_eff.append(0.35 * z_c(p_log[:, p_map[gzmb_p_key]]))
    if pd1_p_key:
        parts_eff.append(0.15 * z_c(p_log[:, p_map[pd1_p_key]]))
    for rg, wt in [("GZMB", 0.20), ("IFNG", 0.15), ("PRF1", 0.10), ("CCL5", 0.05)]:
        if rg in rna_c:
            parts_eff.append(wt * z_c(rna_c[rg]))
    eff_cosmx = np.sum(parts_eff, axis=0).astype(np.float32)

    ep_type = next((t for t in np.unique(ctypes) if "tumor" in t.lower() or "epith" in t.lower()), None)
    rec_mask_c = (ctypes == ep_type) & not_fov_edge
    rec_idx_c = np.where(rec_mask_c)[0]
    type_order_c = sorted(np.unique(ctypes).tolist())

    decomp_c = build_neighborhood_decomposition(
        xy_um, sample_id, ctypes, eff_cosmx, rec_mask_c,
        sender_type=sender_type_c, type_order=type_order_c, r_inner_um=15.0, r_outer_um=75.0,
    )

    obs_c = cosmx.obs.iloc[rec_idx_c]
    area_col = next((c for c in obs_c.columns if "area" in c.lower()), None)
    X_blind_c = np.column_stack([
        np.log1p(np.maximum(obs_c[area_col].to_numpy(dtype=np.float64), 1.0)) if area_col else np.ones(len(rec_idx_c)),
        np.log1p(np.maximum(tots[rec_idx_c].astype(np.float64), 1.0)),
    ])

    cosmx_outcomes = {}
    if hladr_p_key:
        cosmx_outcomes["HLA-DR_prot"] = p_log[rec_idx_c, p_map[hladr_p_key]].astype(np.float64)
    if "HLA-DRA" in rna_c:
        cosmx_outcomes["HLA-DRA_rna"] = rna_c["HLA-DRA"][rec_idx_c].astype(np.float64)
    if "CXCL9" in rna_c:
        cosmx_outcomes["CXCL9_rna"] = rna_c["CXCL9"][rec_idx_c].astype(np.float64)
    if "CXCL10" in rna_c:
        cosmx_outcomes["CXCL10_rna"] = rna_c["CXCL10"][rec_idx_c].astype(np.float64)
    if cd3_p_key:
        cosmx_outcomes[f"NC_BLEED_{cd3_p_key}_prot"] = p_log[rec_idx_c, p_map[cd3_p_key]].astype(np.float64)
    if cd45_p_key:
        cosmx_outcomes["NC_BLEED_CD45_prot"] = p_log[rec_idx_c, p_map[cd45_p_key]].astype(np.float64)

    rna_only = sum(w*z_c(rna_c[g]) for g,w in [("GZMB",.20),("IFNG",.15),("PRF1",.10),("CCL5",.05)])
    dc_rna = build_neighborhood_decomposition(xy_um,sample_id,ctypes,rna_only,rec_mask_c,
                                               sender_type_c,type_order_c,15.,75.)
    bleed = np.column_stack([X_blind_c] + [v for k,v in cosmx_outcomes.items() if "BLEED" in k])
    fit = fit_joint_abundance_and_state(dc_rna,cosmx_outcomes["HLA-DR_prot"],bleed,"stromal_fibroblast",
                                        min_ring_total=4,n_splits=4,block_size_um=300,extra_buffer_um=40)
    pd.DataFrame([dict(inner_um=15,outer_um=75,n=fit.n_eligible,beta=fit.beta_state_1sd,
                       se=fit.se_state_1sd,p=fit.pval_state)]).to_csv(
        OUT_DIR / "cosmx_rna_sender_receiver_bleed.csv",index=False)
    if sensitivity_only:
        return

    disp_candidates = [t for t in type_order_c if t not in (sender_type_c, "other_ambiguous", "unassigned")]
    c_rows = []
    for dr in disp_candidates[:4]:
        for oname, yv in cosmx_outcomes.items():
            jr = fit_joint_abundance_and_state(
                decomp_c, yv, X_blind_c, displaced_reference=dr,
                min_ring_total=4, min_ring_senders=2, include_contact_controls=True,
                nuisance_method="cv_ridge", extra_buffer_um=40.0, block_size_um=300.0, n_splits=4,
            )
            c_rows.append({
                "cohort": "CosMx_Breast_FOVinterior",
                "displaced_reference": dr,
                "outcome": oname,
                "n_eligible": jr.n_eligible,
                "n_clusters": jr.n_clusters,
                "evaluable": jr.evaluable,
                "abstain": jr.abstained_reason,
                "beta_state_1sd": round(jr.beta_state_1sd, 4) if jr.evaluable else np.nan,
                "se_state_1sd": round(jr.se_state_1sd, 4) if jr.evaluable else np.nan,
                "pval_state": jr.pval_state,
                "beta_abundance_1sd": round(jr.beta_abundance_1sd, 4) if jr.evaluable else np.nan,
                "se_abundance_1sd": round(jr.se_abundance_1sd, 4) if jr.evaluable else np.nan,
                "pval_abundance": jr.pval_abundance,
                "diff_state_minus_abundance": round(jr.diff_state_minus_abundance, 4) if jr.evaluable else np.nan,
                "pval_diff": jr.pval_diff,
            })
    df_c = pd.DataFrame(c_rows)
    df_c.to_csv(OUT_DIR / "cosmx_breast_joint_replication.csv", index=False)
    print(f"\n=== COSMX BREAST REPLICATION ({time.time()-t0:.1f}s) ===")
    print(df_c.to_string(index=False))


if __name__ == "__main__":
    if "--cosmx-only" not in sys.argv:
        run_xenium_rcc()
    run_cosmx_breast()
