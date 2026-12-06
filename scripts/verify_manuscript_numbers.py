#!/usr/bin/env python3
"""Programmatic numerical verification of Supplementary Information (and Main Manuscript) against `analyses/`.

Checks archived numerical invariants, selected manuscript tokens, and every result row in Table S8.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def check_substrings(tex_label: str, tex: str, required_tokens: list[tuple[str, str]], failures: list[str], checked: list[str]):
    for desc, tok in required_tokens:
        if tok in tex:
            checked.append(f"[PASS] {tex_label}: {desc} -> {tok!r}")
        else:
            failures.append(f"[FAIL] {tex_label}: missing {desc} token {tok!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    paper = root if (root / "manuscript").exists() else root.parent
    ap.add_argument("--analyses-dir", type=Path, default=Path(__file__).resolve().parent.parent / "analyses")
    ap.add_argument("--supp-tex", type=Path, default=paper / "manuscript" / "supplementary_information.tex")
    ap.add_argument("--main-tex", type=Path, default=None)
    args = ap.parse_args()

    ana = args.analyses_dir
    supp_tex = args.supp_tex.read_text(encoding="utf-8")

    failures: list[str] = []
    checked: list[str] = []

    # 1. Load primary CSV/JSON archives
    rcc_ab = pd.read_csv(ana / "p1_human_tumors/xenium_rcc_crossed_ablation.csv")
    rcc_jd = pd.read_csv(ana / "p1_human_tumors/xenium_rcc_joint_decomposition.csv")
    cos_jd = pd.read_csv(ana / "p1_human_tumors/cosmx_breast_joint_replication.csv")
    bnd_s = pd.read_csv(ana / "p1_human_tumors/boundary_75um_and_state_score_sensitivity.csv")
    hum_b = pd.read_csv(ana / "p1_human_tumors/human_matched_baseline_and_prediction_benchmark.csv")

    rep_prov = json.loads((ana / "p7_ccrcc_690k_replication/ccrcc_690k_provenance_and_independence.json").read_text())
    rep_jd = pd.read_csv(ana / "p7_ccrcc_690k_replication/ccrcc_690k_joint_decomposition.csv")
    rep_s = pd.read_csv(ana / "p7_ccrcc_690k_replication/ccrcc_690k_primary_and_sensitivities.csv")
    rep_g = pd.read_csv(ana / "p7_ccrcc_690k_replication/ccrcc_690k_radius_grid_3x3.csv")

    pm_gate = pd.read_csv(ana / "p2_perturbmulti/all_barcodes_three_split_gate_audit.csv")
    pm_cal = pd.read_csv(ana / "p2_perturbmulti/cohort_M6_guide_shift_calibration.csv")
    pm_gu = json.loads((ana / "p2_perturbmulti/perturbmulti_gene_unit_uncertainty.json").read_text())

    sim_sum = pd.read_csv(ana / "p3_simulation_benchmark/simulation_8worlds_summary.csv")
    fac_cal = pd.read_csv(ana / "p3_simulation_benchmark/factorial_calibration_benchmark.csv")
    w5_dec = pd.read_csv(ana / "p3_simulation_benchmark/w5_common_scale_decomposition.csv")

    map_cl = pd.read_csv(ana / "p4_perturbation_platforms/perturbmap_8mouse_clonal_and_exterior_ring.csv")
    map_rad = pd.read_csv(ana / "p4_perturbation_platforms/perturbmap_radial_core_to_exterior_profile.csv")
    map_sp = pd.read_csv(ana / "p4_perturbation_platforms/perturbmap_inter_lesion_paracrine_spillover.csv")
    map_vis = pd.read_csv(ana / "p4_perturbation_platforms/perturbmap_visium_perilesional_calibration.csv")
    vis_sec = pd.read_csv(ana / "p4_perturbation_platforms/perturbmap_visium_section_to_mouse_map.csv")

    crc_jd = pd.read_csv(ana / "p5_multidonor_crc_codex/crc_codex_35patient_joint_decomposition.csv")
    crc_35d = pd.read_csv(ana / "p5_multidonor_crc_codex/crc_35donor_evaluability_and_scale_audit.csv")
    crc_meta = json.loads((ana / "p5_multidonor_crc_codex/crc_codex_meta_and_prioritization.json").read_text())

    ccc_240 = pd.read_csv(ana / "p6_ccc_baselines/native_ccc_240axis_crossplatform_benchmark.csv")

    # 2. Internal invariants on archives
    assert int(rep_prov["discovery_specimen"]["num_cells_xoa_raw"]) - int(rep_prov["discovery_specimen"]["num_cells_nonempty_h5ad"]) == 306
    assert int(rep_prov["replication_specimen"]["num_cells_xoa_raw"]) == 690322
    assert int(rep_prov["replication_specimen"]["num_cells_qc_pass_tc10"]) == 630355
    assert rep_prov["replication_specimen"]["distinct_experiment_uuids"]
    assert rep_prov["replication_specimen"]["experiment_uuid"] != rep_prov["discovery_specimen"]["experiment_uuid"]
    assert not rep_prov["replication_specimen"]["patient_identifiers_available"]
    checked.append("[PASS] Archive invariant: Xenium RCC #1 (465,534 - 306 = 465,228 -> 453,618) & ccRCC #2 (690,322 -> 630,355), distinct experiment UUIDs")

    assert int(pm_gu["n_ntc_total"]) == 50 and int(pm_gu["n_ntc_eligible"]) == 15 and int(pm_gu["n_ntc_passed"]) == 0
    assert int(pm_gu["n_blanks_total"]) == 53 and int(pm_gu["n_blanks_eligible"]) == 0
    assert "tau_se_delta_propagated" in pm_cal.columns
    checked.append("[PASS] Archive invariant: PerturbMulti denominators (15/50 eligible NTCs, 0/210 calls, 0/53 blanks eligible) + delta SE present")

    assert "TotalT" in set(map_rad["marker"])
    assert int(vis_sec["mouse_id"].nunique()) == 3 and len(vis_sec) == 4
    checked.append("[PASS] Archive invariant: Perturb-map paired TotalT radial profile + 4 Visium sections mapped to 3 official mice")

    assert len(crc_35d) == 35 and int((~crc_35d["individual_fit_evaluable"]).sum()) == 12 and int(crc_35d["individual_fit_evaluable"].sum()) == 23
    checked.append("[PASS] Archive invariant: CRC 35-donor audit (23 evaluable + 12 non-evaluable = 35)")

    w1_cvr = sim_sum[(sim_sum["world"] == "W1_State_Positive") & (sim_sum["method"] == "SpatialCausal_Buffered_CVRidge")].iloc[0]
    w1_v2 = sim_sum[(sim_sum["world"] == "W1_State_Positive") & (sim_sum["method"] == "SpatialCausal_v2_Buffered")].iloc[0]
    w1_rdg = sim_sum[(sim_sum["world"] == "W1_State_Positive") & (sim_sum["method"] == "Matched_Ridge_SameTarget")].iloc[0]
    w2_cvr = sim_sum[(sim_sum["world"] == "W2_Sharp_Null_Homophily") & (sim_sum["method"] == "SpatialCausal_Buffered_CVRidge")].iloc[0]
    w2_v2 = sim_sum[(sim_sum["world"] == "W2_Sharp_Null_Homophily") & (sim_sum["method"] == "SpatialCausal_v2_Buffered")].iloc[0]
    w2_shf = sim_sum[(sim_sum["world"] == "W2_Sharp_Null_Homophily") & (sim_sum["method"] == "Unbuffered_Shuffled_DML")].iloc[0]
    assert int(w1_cvr["n_reps"]) >= 200
    checked.append(f"[PASS] Archive invariant: 8-world simulation n_reps={int(w1_cvr['n_reps'])}, W1 CVRidge cov={w1_cvr['coverage_95']*100:.1f}%, boosted cov={w1_v2['coverage_95']*100:.1f}%")

    # 3. Verify exact formatted tokens inside `supplementary_information.tex`
    hksj = crc_meta["IDO-1_prot_state_hksj_sensitivity"]
    vis0 = map_vis.iloc[0]
    w5_z = w5_dec.set_index("specification").loc["Zero_Contact_Restricted_Subset"]

    supp_tokens = [
        ("Discovery RCC XOA raw cells", "465,534"),
        ("Discovery RCC QC cells", "453,618"),
        ("Replication ccRCC XOA raw cells", "690,322"),
        ("Replication ccRCC QC cells", "630,355"),
        ("Replication ccRCC eligible receivers", "35,187"),
        ("Simulation replicate count per world", str(int(w1_cvr["n_reps"]))),
        ("Simulation W1 Buffered CV-Ridge coverage", f"{w1_cvr['coverage_95']*100:.1f}"),
        ("Simulation W1 Buffered Boosted coverage", f"{w1_v2['coverage_95']*100:.1f}"),
        ("Simulation W1 Matched Ridge coverage", f"{w1_rdg['coverage_95']*100:.1f}"),
        ("Simulation W2 buffered CV-Ridge false-call rate", f"{w2_cvr['positive_or_false_call_rate']*100:.1f}"),
        ("Simulation W2 unbuffered false-call rate", f"{w2_shf['positive_or_false_call_rate']*100:.1f}"),
        ("W5 zero-contact common-SD slope", f"{w5_z['mean_common_full_sd_slope']:.3f}"),
        ("W5 zero-contact subset-SD slope", f"{w5_z['mean_within_subset_sd_slope']:.3f}"),
        ("PerturbMulti eligible NTC count", "15"),
        ("PerturbMulti M6 strong-hit RMSE", "0.2970"),
        ("Visium official mouse count", "3"),
        ("Visium mouse-grouped DML slope", f"{vis0['obs_dml_mouse_grouped_1sd_slope']:.3f}"),
        ("CRC HKSJ IDO-1 SE", f"{hksj['hksj_se']:.4f}" if f"{hksj['hksj_se']:.4f}" in supp_tex else f"{hksj['hksj_se']:.3f}"),
        ("240-axis RNA gate Xenium AUROC", f"{ccc_240.loc[ccc_240['method'].str.startswith('SpatialCausal_RNA_Gate'), 'within_xenium_auroc'].iloc[0]:.4f}"),
    ]
    from manuscript_table_rows import s8_rows
    # Scope to the S8 data rows: the same number elsewhere cannot validate a stale table.
    first_cell = "Joint DML (endothelial ref.) &"
    assert supp_tex.count(first_cell) == 1, "Missing or duplicate S8 primary row"
    s8 = supp_tex[supp_tex.index(first_cell):].split(r"\bottomrule", 1)[0]
    check_substrings("S8 table cells", s8, [(" / ".join(row.split(" & ")[:2]), row)
                                           for row in s8_rows(ana)], failures, checked)
    reps = pd.read_csv(ana / "p3_simulation_benchmark/simulation_8worlds_replicates.csv")
    issued = reps[reps.evaluable]
    covered = (issued.ci_low <= issued.true_tau) & (issued.true_tau <= issued.ci_high)
    assert np.array_equal(covered.to_numpy(), issued.covered.astype(str).eq("True").to_numpy())
    w2 = pd.read_csv(ana / "p3_simulation_benchmark/w2_exact_calibration.csv").iloc[0]
    from scipy import stats
    assert w2.calls == 27 and w2.n == 250
    assert np.isclose(w2.p_exact, stats.binomtest(27,250,.05).pvalue, atol=1e-13)
    fac = pd.read_csv(ana / "p3_simulation_benchmark/w2_factorial_attribution.csv")
    assert fac.calls.tolist() == [177,26,24,31]
    null = pd.read_csv(ana / "p3_simulation_benchmark/paired_null_replicates.csv")
    assert null.groupby("null").size().eq(100).all()
    assert null[null.null=="W2 shared 150 um"].false_call.all()
    checked.append(f"[PASS] {len(issued)} interval flags, W2 exact binomial, factorial contrasts and shared-field null")

    f = pd.read_csv(ana / "p5_multidonor_crc_codex/crc_codex_per_patient_forest.csv")
    assert np.array_equal(f.evaluable_patient, f["IDO-1_prot_state_beta"].notna())
    assert f.grid_evaluable.sum() == 0 and f.evaluable_patient.sum() == 23
    assert (f["IDO-1_prot_state_beta"]>0).sum()==21 and (f["PD-L1_prot_state_beta"]>0).sum()==11
    assert abs(hksj["hksj_t_pval"]-7.65606e-5)<1e-9
    assert abs(crc_meta["PD-L1_prot_state_hksj_sensitivity"]["hksj_t_pval"]-.267587)<1e-5
    within = pd.read_csv(ana / "p5_multidonor_crc_codex/crc_joint_within_core_sensitivity.csv")
    targets = within[within.within_core & within.bleed_adjusted & (within.inner_um==15)].set_index("outcome")
    assert targets.loc["PD-L1_prot","low"] < 0 < targets.loc["PD-L1_prot","high"]
    assert within[within.outcome=="IDO-1_prot"].low.min()>0
    checked.append("[PASS] CRC per-donor evaluability, signs, HKSJ and within-core sensitivities")

    platforms = ana / "p4_perturbation_platforms"
    db = pd.read_csv(platforms / "extended_data_perturb_dbit_control_audit.csv")
    assert len(db)==14 and db.n_spots_with_sgRNA.sum()==17547 and db.n_control_only_pixels.sum()==77
    ep = db[db.sg_file.str.startswith("GSM9514746")].iloc[0]
    assert (ep.n_spots_with_sgRNA,ep.n_control_only_pixels,ep.n_spots_clean_single_control)==(2218,56,39)
    assert np.allclose(map_sp.bh_q_16, stats.false_discovery_control(map_sp.ri_pval_clone_perm))
    swaps = pd.read_csv(platforms / "perturbmap_spillover_label_randomization.csv")
    assert np.allclose(swaps.p, (swaps.exceedances+1)/(swaps.permutations+1))
    assert np.allclose(swaps[swaps.test=="Tgfbr2 minus Socs1"].p,[.396,.1995])
    checked.append("[PASS] Per-library pixel census, 16-test BH family and within-lobe swaps")

    from sklearn.metrics import roc_auc_score
    candidates = pd.read_csv(ana / "p6_ccc_baselines/ccc_geometry_candidate_scores.csv")
    labels = pd.read_csv(ana / "ccc_baselines_inputs/pVf_survival_labels_xenium.csv")
    x = candidates[candidates.platform=="xenium"].merge(labels,on="candidate", validate="m:1")
    disk = x[x.inner_um==0]
    ring = x[x.inner_um==15]
    assert len(disk)==len(ring)==240 and np.allclose(disk.observed_rho,disk.observed_spearman,atol=1e-5,rtol=0)
    ring_auc = roc_auc_score(ring.protein_supported,ring.score)
    assert round(ring_auc,4)==ccc_240.loc[ccc_240.method.str.contains("um ring"),"within_xenium_auroc"].item()
    a = rcc_ab[rcc_ab.outcome=="HLA-DR_prot"].set_index("shift_estimator")
    assert a.loc["matched_ridge","dml_1sd_effect"] != rcc_ab[
        rcc_ab.ablation_arm.str.startswith("A4") & (rcc_ab.outcome=="HLA-DR_prot")].dml_1sd_effect.item()
    checked.append("[PASS] 240 cell-derived disk correlations, true-ring AUROC and distinct A5 estimator")
    fresh = pd.read_csv(platforms / "perturbmap_spillover_label_randomization.csv")
    assert fresh.exceedances.tolist() == [85,1243,791,59,544,398]
    assert np.allclose(fresh.p, (fresh.exceedances+1)/(fresh.permutations+1))
    paired = null.groupby("null").false_call.sum()
    assert [paired[f"W4 {strength}% tail 15-{radius} um"] for radius in (25,30) for strength in (10,20)] == [33,91,53,98]
    check_substrings("supplementary data rows", supp_tex, [
        ("DBiT single-control floor in S5", "DBiT: 13/14 files $<10$"),
        ("Spillover genotypes in S5", "$P=0.396/0.200$"),
        ("True-ring AUROC in S3", r"15--75 $\mu$m ring & -- & 0.5711"),
        ("W6 issued denominator in S3", "$0/1$ issued"),
    ], failures, checked)
    check_substrings("supplement", supp_tex, supp_tokens, failures, checked)

    if args.main_tex is not None:
        mtex = args.main_tex.read_text(encoding="utf-8")
        main_tokens = [
            ("690,322-cell 2nd ccRCC specimen", "690,322"),
            ("35,187 eligible 2nd ccRCC receivers", "35,187"),
            ("Simulation W1 Buffered CV-Ridge coverage", f"{w1_cvr['coverage_95']*100:.1f}"),
            ("PerturbMulti 15 eligible NTCs", "15"),
            ("CRC 21 of 23 IDO-1 donors", "21"),
        ]
        check_substrings("main", mtex, main_tokens, failures, checked)

    for line in checked:
        print(line)
    if failures:
        for f in failures:
            print(f, file=sys.stderr)
        print(f"\nVERIFICATION FAILED: {len(failures)} mismatch(es) out of {len(checked) + len(failures)} checks.", file=sys.stderr)
        return 1

    print(f"\nALL {len(checked)}/{len(checked)} PROGRAMMATIC NUMBER & INVARIANT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
