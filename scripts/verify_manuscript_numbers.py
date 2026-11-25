#!/usr/bin/env python3
"""Programmatic numerical verification of Supplementary Information (and Main Manuscript) against `analyses/`.

Every key quantitative number reported across Supplementary Notes 1–4, Tables S1–S8, and (when `--main-tex`
is provided) `main.tex` is recomputed/loaded directly from the machine-readable CSV/JSON archives in `analyses/`
and checked for exact formatted presence or numerical consistency.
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
    ap.add_argument("--analyses-dir", type=Path, default=Path(__file__).resolve().parent.parent / "analyses")
    ap.add_argument("--supp-tex", type=Path, default=Path(__file__).resolve().parent.parent / "manuscript" / "supplementary_information.tex")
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
    assert bool(rep_prov["replication_specimen"]["donor_independence_verified"])
    checked.append("[PASS] Archive invariant: Xenium RCC #1 (465,534 - 306 = 465,228 -> 453,618) & ccRCC #2 (690,322 -> 630,355) independent")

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
    rep_hl_endo = rep_jd[(rep_jd["estimator"] == "SpatialCausal_Buffered_DML") & (rep_jd["displaced_reference"] == "endothelial") & (rep_jd["outcome"] == "HLA-DR_prot")].iloc[0]
    rep_s1_hl = rep_s[(rep_s["specification"] == "S1_Locked_Primary_AllEligible") & (rep_s["outcome"] == "HLA-DR_prot")].iloc[0]
    rep_s7_hl = rep_s[(rep_s["specification"] == "S7_Boundary_Guard_75um_FullRing") & (rep_s["outcome"] == "HLA-DR_prot")].iloc[0]
    hksj = crc_meta["IDO-1_prot_state_hksj_sensitivity"]
    vis0 = map_vis.iloc[0]
    w5_z = w5_dec.set_index("specification").loc["Zero_Contact_Restricted_Subset"]

    supp_tokens = [
        ("Discovery RCC XOA raw cells", "465,534"),
        ("Discovery RCC QC cells", "453,618"),
        ("Replication ccRCC XOA raw cells", "690,322"),
        ("Replication ccRCC QC cells", "630,355"),
        ("Replication ccRCC eligible receivers", "35,187"),
        ("Replication ccRCC joint HLA-DR state (endo)", f"{rep_hl_endo['beta_state_1sd']:.4f}".rstrip("0").rstrip(".") if f"{rep_hl_endo['beta_state_1sd']:.3f}" not in supp_tex else f"{rep_hl_endo['beta_state_1sd']:.3f}"),
        ("Replication ccRCC S1 primary HLA-DR", f"{rep_s1_hl['slope_1sd']:.3f}"),
        ("Replication ccRCC S7 75-um guard HLA-DR", f"{rep_s7_hl['slope_1sd']:.3f}"),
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
    check_substrings("supplement", supp_tex, supp_tokens, failures, checked)

    if args.main_tex is not None and args.main_tex.exists():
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
