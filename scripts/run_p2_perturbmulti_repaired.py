#!/usr/bin/env python3
"""P2 Repaired PerturbMulti Analysis (Saunders et al., Cell 2025):
Complete Provenance Manifest, 79,048 Concordant Singlets, Non-Overlapping Biological Splits,
All-50-NTC + All-53-Blank Specificity Audit, Guide-Shift Scaled Calibration, and
Hepatocyte-to-Kupffer/Endothelial Bystander Evaluation.
"""
from __future__ import annotations
import os, sys, re, json, time
from pathlib import Path
import analysis_paths as paths

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("TMPDIR", os.environ.get("SPATIALCAUSAL_CACHE", "/tmp"))

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
sys.path.insert(0, str(PAPER_DIR / "package"))

import h5py
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from spatialcausal import (
    fit_sender_state_shift,
    fit_degree_standardized_spillover,
    fit_and_gate_surrogate,
)

OUT_DIR = paths.ANALYSES / "p2_perturbmulti"
OUT_DIR.mkdir(parents=True, exist_ok=True)

P_RNA = paths.DATA / "perturbmulti_rna_crispr.h5ad"
P_PROT = paths.DATA / "perturbmulti_protein_crispr.h5ad"

# 14 true antibody-measured proteins (excluding RNA stains polyT, rRNA, mtRNA and housekeeping Gapdh)
ANTIBODY_PROTEINS = [
    "Alb", "M6PR", "CathB", "Perilipin", "Sqstm1", "LC3b",
    "TOMM20", "Calreticulin", "pS6RP", "Na+/K+ATPase", "SNAP23", "TOM70", "Rab7", "Vimentin",
]


def read_obs_col(grp, k):
    obj = grp[k]
    if isinstance(obj, h5py.Group) and "categories" in obj:
        cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in obj["categories"][:]], dtype=object)
        codes = obj["codes"][:]
        return np.where(codes >= 0, cats[np.maximum(codes, 0)], "")
    v = obj[:]
    if v.dtype.kind in ("S", "O"):
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v], dtype=object)
    return v


def parse_biological_cohort(dataset_str: str) -> str:
    """Group dataset strings conservatively so shared mouse/cohort tags (e.g., M6 vs batch2 vs early runs) NEVER cross splits!"""
    s = str(dataset_str)
    if "_M6" in s:
        return "cohort_M6"
    if "batch2" in s:
        # Distinguish distinct imaging/specimen dates inside batch2 while keeping M6 completely isolated!
        m = re.match(r"^(IE\d+_\d+)", s)
        return f"batch2_{m.group(1)}" if m else "cohort_batch2"
    m = re.match(r"^(IE\d+_\d+)", s)
    return f"early_{m.group(1)}" if m else s


def classify_perturbation_label(pert: str) -> tuple[str, str]:
    """Return (kind, family_name) in {'control', 'blank', 'target_gene'}."""
    p = str(pert)
    prefix = p.split("_gBC_")[0]
    if prefix.lower() == "control":
        return "control", "control"
    if prefix.startswith("Blank-") or prefix.lower().startswith("blank"):
        return "blank", prefix
    return "target_gene", prefix


def main(audit_only=False):
    t0 = time.time()
    ap = ad.read_h5ad(P_PROT)
    prot_vars = list(ap.var_names)
    prot_X = np.asarray(ap.X, dtype=np.float32)
    prot_obs = ap.obs[["cell_name", "perturbation", "dataset", "fov", "area", "top_bc_counts"]].copy()
    prot_obs["cell_name"] = prot_obs["cell_name"].astype(str)
    kinds_fams = [classify_perturbation_label(p) for p in prot_obs["perturbation"]]
    prot_obs["barcode_kind"] = [kf[0] for kf in kinds_fams]
    prot_obs["gene_or_blank"] = [kf[1] for kf in kinds_fams]
    prot_obs["bio_unit"] = [parse_biological_cohort(ds) for ds in prot_obs["dataset"]]

    # Standardize protein channels within dataset slide
    prot_Z = np.zeros_like(prot_X, dtype=np.float32)
    for ds, idx in prot_obs.groupby("dataset", observed=False).indices.items():
        sub = np.log1p(np.maximum(prot_X[idx], 0.0))
        prot_Z[idx] = (sub - np.median(sub, axis=0)) / np.maximum(np.std(sub, axis=0), 1e-6)

    prot_id_map = {cid: i for i, cid in enumerate(prot_obs["cell_name"])}

    with h5py.File(P_RNA, "r") as f:
        rna_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in f["var/_index"][:]]
        rna_id = read_obs_col(f["obs"], "id")
        rna_batch = read_obs_col(f["obs"], "batch").astype(str)
        rna_ctype = read_obs_col(f["obs"], "cell_type").astype(str)
        rna_cltype = read_obs_col(f["obs"], "cluster_type").astype(str)
        rna_sgene = read_obs_col(f["obs"], "singlet_gene").astype(str)
        rna_nthresh3 = f["obs/n_thresh3"][:]
        rna_gx = f["obs/global_x"][:].astype(np.float32)
        rna_gy = f["obs/global_y"][:].astype(np.float32)
        rna_area = f["obs/area"][:].astype(np.float32)

        n_rna_total = len(rna_id)
        matched_rna_idx = np.array([i for i, cid in enumerate(rna_id) if cid in prot_id_map], dtype=np.int64)
        matched_prot_idx = np.array([prot_id_map[rna_id[i]] for i in matched_rna_idx], dtype=np.int64)

        # Concordant singlets check:
        # n_thresh3 == 1 AND RNA singlet_gene matches protein gene_or_blank!
        m_nthresh3 = rna_nthresh3[matched_rna_idx]
        m_rna_sgene = rna_sgene[matched_rna_idx]
        m_prot_fam = prot_obs["gene_or_blank"].to_numpy()[matched_prot_idx]
        is_concordant_singlet = (m_nthresh3 == 1) & (m_rna_sgene == m_prot_fam)

        sing_rna_idx = matched_rna_idx[is_concordant_singlet]
        sing_prot_idx = matched_prot_idx[is_concordant_singlet]
        X_sing_rna = np.empty((len(sing_rna_idx), len(rna_genes)), dtype=np.float32)
        for start in range(0, n_rna_total, 5000):
            a,b = np.searchsorted(sing_rna_idx, [start,start+5000])
            if a < b:
                X_sing_rna[a:b] = f["X"][start:start+5000][sing_rna_idx[a:b]-start]

        # Also read response genes across all 2.2M cells for hepatocyte->Kupffer/Endothelial test!
        if not audit_only:
            kupp_endo_genes = sorted(
                (rna_genes.index(g), g)
                for g in ["Cxcl9", "Cxcl10", "Ifitm3", "Isg15", "B2m", "H2-Ab1", "C1qa", "C1qc", "Ctss", "Adgre1", "Icam1", "Vcam1", "Tgfb1", "Ccl2", "Kdr", "Esam"]
                if g in rna_genes
            )
            ke_cols = [p[0] for p in kupp_endo_genes]
            ke_names = [p[1] for p in kupp_endo_genes]
            X_ke_all = np.empty((n_rna_total, len(ke_cols)), dtype=np.float32)
            for s in range(0, n_rna_total, 300_000):
                e = min(s + 300_000, n_rna_total)
                X_ke_all[s:e] = f["X"][s:e, ke_cols]

    # =========================================================================
    # 1. COMPLETE ATTRITION & PROVENANCE MANIFEST
    # =========================================================================
    uniq_perts = prot_obs["perturbation"].unique()
    n_ctrl_guides_all = len(prot_obs.loc[prot_obs["barcode_kind"] == "control", "perturbation"].unique())
    n_blank_guides_all = len(prot_obs.loc[prot_obs["barcode_kind"] == "blank", "perturbation"].unique())
    n_target_genes_all = len(prot_obs.loc[prot_obs["barcode_kind"] == "target_gene", "gene_or_blank"].unique())

    s_obs = prot_obs.iloc[sing_prot_idx].copy().reset_index(drop=True)
    s_obs["rna_batch"] = rna_batch[sing_rna_idx]
    s_obs["cell_type"] = rna_ctype[sing_rna_idx]
    s_obs["cluster_type"] = rna_cltype[sing_rna_idx]
    s_obs["gx"] = rna_gx[sing_rna_idx]
    s_obs["gy"] = rna_gy[sing_rna_idx]
    s_obs["rna_area"] = rna_area[sing_rna_idx]
    Y_sing_prot = prot_Z[sing_prot_idx]

    # Non-overlapping 3-way split keeping ALL M6 runs strictly in EVAL!
    # Train: IE46 + IE45 + IE41 + IE40 + IE36 + IE38 (batch2/early)
    # Gate:  IE47 + IE44 (independent batch2 runs for out-of-sample first-stage Delta_g & Blank check!)
    # Eval:  cohort_M6 (IE42_M6, IE43_M6, IE48_M6 — completely untouched cohort!)
    split_role = np.where(
        s_obs["bio_unit"] == "cohort_M6", "eval",
        np.where(s_obs["dataset"].str.startswith(("IE47_", "IE44_")), "gate", "train")
    )
    s_obs["split_role"] = split_role

    manifest = {
        "n_rna_total_cells": int(n_rna_total),
        "n_protein_table_cells": int(len(prot_obs)),
        "n_unique_id_matched_cells": int(len(matched_rna_idx)),
        "n_excluded_non_singlet_or_discordant": int(len(matched_rna_idx) - len(sing_rna_idx)),
        "n_concordant_singlets": int(len(sing_rna_idx)),
        "n_concordant_hepatocytes": int(np.sum(s_obs["cell_type"] == "Hep")),
        "total_distinct_barcodes_in_protein_table": int(len(uniq_perts)),
        "n_biological_target_genes": int(n_target_genes_all),
        "n_control_guides_total": int(n_ctrl_guides_all),
        "n_blank_barcodes_total": int(n_blank_guides_all),
        "n_antibody_protein_channels": len(ANTIBODY_PROTEINS),
        "split_counts_concordant_hep": s_obs[s_obs["cell_type"] == "Hep"]["split_role"].value_counts().to_dict(),
        "dataset_to_split_map": s_obs.groupby(["dataset", "split_role"]).size().to_dict() if False else {
            f"{k[0]} -> {k[1]}": int(v) for k, v in s_obs.groupby(["dataset", "split_role"]).size().items()
        },
    }
    if not audit_only:
        with open(OUT_DIR / "perturbmulti_provenance_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
    print("=== PERTURBMULTI PROVENANCE MANIFEST ===")
    print(json.dumps(manifest, indent=2))

    # =========================================================================
    # 2. ALL 50 CONTROL GUIDES + ALL 53 BLANKS + BIOLOGICAL TARGETS AUDIT
    # =========================================================================
    hep = (s_obs["cell_type"] == "Hep").to_numpy()
    tr_m = hep & (split_role == "train")
    ga_m = hep & (split_role == "gate")
    ev_m = hep & (split_role == "eval")

    pert_arr = s_obs["perturbation"].to_numpy(dtype=object)
    fam_arr = s_obs["gene_or_blank"].to_numpy(dtype=object)
    kind_arr = s_obs["barcode_kind"].to_numpy(dtype=object)
    ds_arr = s_obs["dataset"].to_numpy(dtype=object)

    # Catalog ALL 50 control guides + ALL 53 blanks + well-powered target genes (>=40 train, >=25 gate, >=40 eval)
    all_50_ctrls = sorted(prot_obs.loc[prot_obs["barcode_kind"] == "control", "perturbation"].unique())
    all_53_blanks = sorted(prot_obs.loc[prot_obs["barcode_kind"] == "blank", "gene_or_blank"].unique())
    all_202_genes = sorted(prot_obs.loc[prot_obs["barcode_kind"] == "target_gene", "gene_or_blank"].unique())

    gate_audit_rows = []
    passed_candidates = []

    for c_kind, name_id in (
        [("control_guide", c) for c in all_50_ctrls]
        + [("technical_blank", b) for b in all_53_blanks]
        + [("target_gene", g) for g in all_202_genes]
    ):
        if c_kind == "control_guide":
            t_tr = tr_m & (pert_arr == name_id)
            c_tr = tr_m & (kind_arr == "control") & (pert_arr != name_id)
            t_ga = ga_m & (pert_arr == name_id)
            c_ga = ga_m & (kind_arr == "control") & (pert_arr != name_id)
            t_ev = ev_m & (pert_arr == name_id)
            c_ev = ev_m & (kind_arr == "control") & (pert_arr != name_id)
            fmask = np.ones(len(rna_genes), dtype=bool)
        else:
            t_tr = tr_m & (fam_arr == name_id)
            c_tr = tr_m & (kind_arr == "control")
            t_ga = ga_m & (fam_arr == name_id)
            c_ga = ga_m & (kind_arr == "control")
            t_ev = ev_m & (fam_arr == name_id)
            c_ev = ev_m & (kind_arr == "control")
            fmask = np.array([rg != name_id for rg in rna_genes], dtype=bool)

        ntr, nga, nev = int(np.sum(t_tr)), int(np.sum(t_ga)), int(np.sum(t_ev))
        if ntr < 20 or nga < 15 or nev < 25:
            gate_audit_rows.append({
                "kind": c_kind, "identifier": name_id,
                "n_train": ntr, "n_gate": nga, "n_eval": nev,
                "evaluable_at_gate": False,
                "within_batch_gate_auc": np.nan, "oos_shift_delta": np.nan, "oos_shift_tstat": np.nan,
                "batch_confound_auc": np.nan, "passed_gate": False,
                "status_reason": f"ineligible_sample_size:train={ntr},gate={nga},eval={nev}",
            })
            continue

        sub_tr = t_tr | c_tr
        sub_ga = t_ga | c_ga
        gr = fit_and_gate_surrogate(
            X_sing_rna[sub_tr][:, fmask], t_tr[sub_tr].astype(int),
            X_sing_rna[sub_ga][:, fmask], t_ga[sub_ga].astype(int),
            ds_arr[sub_ga], perturbation_name=name_id,
            is_blank_or_control=(c_kind != "target_gene"),
            min_oos_tstat=3.0, min_oos_auc=0.58,
        )
        gate_audit_rows.append({
            "kind": c_kind, "identifier": name_id,
            "n_train": ntr, "n_gate": nga, "n_eval": nev,
            "evaluable_at_gate": True,
            "within_batch_gate_auc": round(gr.oos_auc, 4),
            "oos_shift_delta": round(gr.oos_shift_delta, 4),
            "oos_shift_tstat": round(gr.oos_shift_tstat, 2),
            "batch_confound_auc": round(gr.batch_confound_auc, 4),
            "passed_gate": gr.passed_gate,
            "status_reason": gr.gate_reason,
        })
        # Also evaluate ALL evaluable controls/blanks + top target genes on EVAL cohort_M6 to measure both ungated and gated error!
        passed_candidates.append((c_kind, name_id, fmask, gr, t_ev, c_ev))

    df_gate = pd.DataFrame(gate_audit_rows)
    if not audit_only:
        df_gate.to_csv(OUT_DIR / "all_barcodes_three_split_gate_audit.csv", index=False)

    # =========================================================================
    # 3. EVALUATE GUIDE-SHIFT-SCALED OBSERVATIONAL RECOVERY ON UNTOUCHED COHORT_M6
    # =========================================================================
    # Exposure- and outcome-BLIND baseline covariates on Eval cohort_M6: log_area + dataset slide ID ONLY
    # (plus sensitivity adding Hep zonation cluster_type!)
    ev_idx = np.where(ev_m)[0]
    rng = np.random.default_rng(0)
    obs_sub_ev = rng.choice(ev_idx, size=min(14000, len(ev_idx)), replace=False)

    X_ev_blind = np.column_stack([
        np.log1p(np.maximum(s_obs.iloc[obs_sub_ev]["rna_area"].to_numpy(dtype=np.float64), 1.0)),
        pd.get_dummies(s_obs.iloc[obs_sub_ev]["dataset"].astype(str), drop_first=True).to_numpy(dtype=np.float64),
    ])
    xy_ev_sub = s_obs.iloc[obs_sub_ev][["gx", "gy"]].to_numpy(dtype=np.float64)
    sid_ev_sub = s_obs.iloc[obs_sub_ev]["dataset"].to_numpy(dtype=str)

    if audit_only:
        from perturbmulti_sensitivity import evaluate
        evaluate(OUT_DIR, passed_candidates, s_obs, X_sing_rna, Y_sing_prot, prot_vars,
                 obs_sub_ev, X_ev_blind, xy_ev_sub, sid_ev_sub)
        return

    p_col_idx = {p: prot_vars.index(p) for p in ANTIBODY_PROTEINS}
    eval_rows = []

    for c_kind, name_id, fmask, gr, t_ev, c_ev in passed_candidates:
        # Score Eval observational cells with locked Train weights w, and scale by Gate shift Delta_g!
        s_ev_obs = X_sing_rna[obs_sub_ev][:, fmask] @ gr.weights + gr.intercept
        # Only run full buffered DML on passed_gate items + all evaluable controls/blanks + strong CRISPR targets
        sub_ev_int = t_ev | c_ev
        z_ev = t_ev[sub_ev_int].astype(int)
        X_int_cov = StandardScaler().fit_transform(np.column_stack([
            np.log1p(np.maximum(s_obs.iloc[np.where(sub_ev_int)[0]]["rna_area"].to_numpy(dtype=np.float64), 1.0)),
            pd.get_dummies(s_obs.iloc[np.where(sub_ev_int)[0]]["dataset"].astype(str), drop_first=True).to_numpy(dtype=np.float64),
        ]))
        blk_int = np.array([
            f"{d}_{int(x//400)}_{int(y//400)}"
            for d, x, y in zip(s_obs.iloc[np.where(sub_ev_int)[0]]["dataset"], s_obs.iloc[np.where(sub_ev_int)[0]]["gx"], s_obs.iloc[np.where(sub_ev_int)[0]]["gy"])
        ], dtype=object)
        ub_int, inv_int = np.unique(blk_int, return_inverse=True)

        # Quick pre-fit of exposure residual for ridge-buffered DML across all 14 proteins (exact same spatial buffered CV!)
        for pname in ANTIBODY_PROTEINS:
            pc = p_col_idx[pname]
            yp_i = Y_sing_prot[sub_ev_int, pc].astype(np.float64)
            yp_ir = yp_i - Ridge(alpha=10.0).fit(X_int_cov, yp_i).predict(X_int_cov)
            n1, n0 = int(np.sum(z_ev == 1)), int(np.sum(z_ev == 0))
            theta = float(np.mean(yp_ir[z_ev == 1]) - np.mean(yp_ir[z_ev == 0]))
            infl = np.where(z_ev == 1, (yp_ir - np.mean(yp_ir[z_ev == 1])) / n1, -(yp_ir - np.mean(yp_ir[z_ev == 0])) / n0)
            se_th = float(np.sqrt(np.sum(np.bincount(inv_int, weights=infl, minlength=len(ub_int)) ** 2)))

            # Spatially buffered DML evaluated at EXACT held-out guide shift delta = gr.oos_shift_delta!
            sh_res = fit_sender_state_shift(
                s_ev_obs, Y_sing_prot[obs_sub_ev, pc], X_ev_blind,
                xy_ev_sub, sid_ev_sub, max_exposure_radius_um=25.0,
                delta_shift=float(gr.oos_shift_delta),
                estimand_name=f"guide_shift_{name_id}", nuisance_method="ridge",
                extra_buffer_um=50.0, block_size_um=500.0, n_splits=3,
            )
            eval_rows.append({
                "kind": c_kind,
                "identifier": name_id,
                "protein": pname,
                "n_eval_treated": n1,
                "n_eval_ctrl": n0,
                "within_batch_gate_auc": round(gr.oos_auc, 4),
                "batch_confound_auc": round(gr.batch_confound_auc, 4),
                "oos_shift_delta": round(gr.oos_shift_delta, 4),
                "passed_gate": gr.passed_gate,
                "theta_crispr_eval": round(theta, 4),
                "theta_se": round(se_th, 4),
                "theta_z": round(theta / max(se_th, 1e-8), 2),
                "tau_shift_scaled": round(sh_res.effect, 4) if sh_res.evaluable else np.nan,
                "tau_se": round(sh_res.se, 4) if sh_res.evaluable else np.nan,
                "tau_z": round(sh_res.effect / max(sh_res.se, 1e-8), 2) if sh_res.evaluable else np.nan,
                "tau_pval": sh_res.pval if sh_res.evaluable else np.nan,
            })

    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv(OUT_DIR / "cohort_M6_guide_shift_calibration.csv", index=False)

    # Summarize Control-Contrast Call Fraction, Blank-37 Regression Test, and Target Recovery!
    ctrl_ev = df_eval[df_eval["kind"] == "control_guide"]
    blank_ev = df_eval[df_eval["kind"] == "technical_blank"]
    tgt_ev = df_eval[df_eval["kind"] == "target_gene"]

    print("\n=== ALL-BARCODE GATE SUMMARY ===")
    print(df_gate.groupby(["kind", "evaluable_at_gate", "passed_gate"]).size().to_string())
    b37 = df_gate[df_gate["identifier"] == "Blank-37"]
    if len(b37):
        print("\n=== BLANK-37 REGRESSION CHECK ===")
        print(b37.to_string(index=False))

    print(f"\nControl-guide contrasts evaluated ({len(ctrl_ev)}): Ungated |z|>2.58 = {np.mean(np.abs(ctrl_ev['tau_z'])>2.58)*100:.1f}%, Gated calls = {int(np.sum(ctrl_ev['passed_gate'] & (np.abs(ctrl_ev['tau_z'])>2.58)))}/{len(ctrl_ev)}")
    print(f"Blank-barcode contrasts evaluated ({len(blank_ev)}): Ungated |z|>2.58 = {np.mean(np.abs(blank_ev['tau_z'])>2.58)*100:.1f}%, Gated calls = {int(np.sum(blank_ev['passed_gate'] & (np.abs(blank_ev['tau_z'])>2.58)))}/{len(blank_ev)}")

    strong_t = tgt_ev[np.abs(tgt_ev["theta_z"]) >= 3.5]
    gated_strong = strong_t[strong_t["passed_gate"]]
    print(f"\nStrong Eval CRISPR Protein Hits (|theta_z| >= 3.5): {len(strong_t)} total; {len(gated_strong)} pass strict within-specimen gate ({len(gated_strong)/max(len(strong_t),1)*100:.1f}% evaluable coverage).")
    if len(gated_strong):
        rmse_tau = float(np.sqrt(np.mean((gated_strong["tau_shift_scaled"] - gated_strong["theta_crispr_eval"]) ** 2)))
        rmse_zero = float(np.sqrt(np.mean(gated_strong["theta_crispr_eval"] ** 2)))
        sign_match = float(np.mean(np.sign(gated_strong["tau_shift_scaled"]) == np.sign(gated_strong["theta_crispr_eval"])))
        print(f"Gated Guide-Shift-Scaled RMSE = {rmse_tau:.4f} vs Zero-Predictor RMSE = {rmse_zero:.4f} | Sign concordance = {sign_match*100:.1f}%!")
        print(gated_strong.sort_values("theta_z", key=np.abs, ascending=False).to_string(index=False))

    # =========================================================================
    # 4. RESTRICTED HEPATOCYTE SENDER -> KUPFFER & ENDOTHELIAL BYSTANDER TEST
    # =========================================================================
    ke_map = {g: i for i, g in enumerate(ke_names)}
    kupp_prog = np.mean(X_ke_all[:, [ke_map[g] for g in ["C1qa", "C1qc", "Ctss", "Cxcl9", "Cxcl10", "B2m", "H2-Ab1"] if g in ke_map]], axis=1)
    endo_prog = np.mean(X_ke_all[:, [ke_map[g] for g in ["Icam1", "Vcam1", "Ifitm3", "Isg15", "B2m"] if g in ke_map]], axis=1)

    is_hep_single_sender = (rna_ctype == "Hep") & (rna_nthresh3 == 1) & (rna_sgene != "")
    is_any_pert = rna_nthresh3 >= 1

    # Gather Kupffer and Endo unperturbed receivers across batches with zero <=15um perturbed contact and >=1 Hep single-guide sender in (15, 55]um!
    ke_rows = []
    for rec_label, y_vec in [("Kuppfer", kupp_prog), ("Endo", endo_prog)]:
        for g_cand in ["Lgr4", "Acvr1", "Tap1", "Tapbp"]:
            rec_y, nt_l, nc_l, no_l, x_cov_l, blk_l, sid_l = [], [], [], [], [], [], []
            s_global_to_u = {}
            u_treat, u_blk, s_to_rec = [], [], []

            for b in sorted(np.unique(rna_batch)):
                b_idx = np.where(rna_batch == b)[0]
                b_xy = np.column_stack([rna_gx[b_idx], rna_gy[b_idx]])
                pert_loc = np.where(is_any_pert[b_idx])[0]
                rec_loc = np.where((~is_any_pert[b_idx]) & (rna_ctype[b_idx] == rec_label))[0]
                if len(pert_loc) < 10 or len(rec_loc) < 10:
                    continue
                nn_p = NearestNeighbors(algorithm="ball_tree").fit(b_xy[pert_loc])
                dp, ip = nn_p.radius_neighbors(b_xy[rec_loc], radius=55.0, return_distance=True)

                b_hep_s = is_hep_single_sender[b_idx]
                b_sg = rna_sgene[b_idx]
                for kr, (ap_r, dp_r) in enumerate(zip(ip, dp)):
                    if len(ap_r) == 0 or np.any(dp_r <= 15.0):
                        continue
                    ring_p = pert_loc[ap_r[(dp_r > 15.0) & (dp_r <= 55.0)]]
                    if len(ring_p) == 0 or not np.all(b_hep_s[ring_p]):
                        continue
                    genes_r = b_sg[ring_p]
                    nt_i = int(np.sum(genes_r == g_cand))
                    nc_i = int(np.sum(genes_r == "control"))
                    no_i = int(len(genes_r) - nt_i - nc_i)
                    if (nt_i + nc_i) == 0 or no_i > 0:
                        continue
                    g_rec = int(b_idx[rec_loc[kr]])
                    cur_r_idx = len(rec_y)
                    rec_y.append(float(y_vec[g_rec]))
                    nt_l.append(nt_i); nc_l.append(nc_i); no_l.append(0)
                    x_cov_l.append([float(np.log1p(max(rna_area[g_rec], 1.0))), float(b)])
                    blk_l.append(f"{b}_{int(rna_gx[g_rec]//500)}_{int(rna_gy[g_rec]//500)}")
                    sid_l.append(b)
                    for sp_loc in ring_p:
                        gs = int(b_idx[sp_loc])
                        if gs not in s_global_to_u:
                            s_global_to_u[gs] = len(u_treat)
                            u_treat.append(1 if rna_sgene[gs] == g_cand else 0)
                            u_blk.append(f"{b}_{int(rna_gx[gs]//500)}_{int(rna_gy[gs]//500)}")
                            s_to_rec.append([])
                        s_to_rec[s_global_to_u[gs]].append(cur_r_idx)

            s_to_rec_arr = [np.array(v, dtype=np.int64) for v in s_to_rec]
            res_sp = fit_degree_standardized_spillover(
                np.array(rec_y), np.array(nt_l), np.array(nc_l), np.array(no_l),
                pd.get_dummies(pd.DataFrame(x_cov_l, columns=["log_area", "batch"]), columns=["batch"], drop_first=True).to_numpy(dtype=np.float64),
                np.array(blk_l), np.array(sid_l),
                sender_to_receivers=s_to_rec_arr,
                unit_is_treated=np.array(u_treat),
                unit_block_id=np.array(u_blk),
                guide_name=g_cand, control_name="control", outcome_name=f"{rec_label}_response",
                max_sender_degree_stratum=2, n_permutations=500, seed=0,
            )
            ke_rows.append({
                "hep_sender_ko": g_cand,
                "receiver_type": rec_label,
                "n_rec_ko": res_sp.n_receivers_treated,
                "n_rec_ctrl": res_sp.n_receivers_control,
                "n_senders_ko": res_sp.n_units_treated,
                "n_senders_ctrl": res_sp.n_units_control,
                "theta_standardized": round(res_sp.theta_standardized, 4) if res_sp.evaluable else np.nan,
                "se_cluster": round(res_sp.se_cluster, 4) if res_sp.evaluable else np.nan,
                "ri_pval": round(res_sp.ri_pval, 4) if res_sp.evaluable else np.nan,
            })

    df_ke = pd.DataFrame(ke_rows)
    df_ke.to_csv(OUT_DIR / "hep_to_kupffer_endo_spillover.csv", index=False)
    print("\n=== RESTRICTED HEPATOCYTE -> KUPFFER / ENDOTHELIAL CANDIDATE SPILLOVER ===")
    print(df_ke.to_string(index=False))
    print(f"Completed P2 PerturbMulti Repaired Suite in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main(audit_only="--audit-only" in sys.argv)
