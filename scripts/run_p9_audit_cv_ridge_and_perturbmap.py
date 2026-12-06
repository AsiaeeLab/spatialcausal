"""Perturb-map receiver-genotype & control-pool sensitivity check."""
from __future__ import annotations
import glob, json, os, sys
from pathlib import Path
import analysis_paths as paths
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "package"))
from spatialcausal.perturbation import fit_degree_standardized_spillover


def poly_area_and_boundary(geom: dict, max_pts: int = 120) -> tuple[float, np.ndarray]:
    gtype = geom.get("type", "")
    polys = []
    if gtype == "Polygon":
        polys = [np.asarray(geom["coordinates"][0], dtype=np.float64)]
    elif gtype == "MultiPolygon":
        polys = [np.asarray(p[0], dtype=np.float64) for p in geom["coordinates"] if np.asarray(p[0]).ndim == 2]
    b_list = []
    for pts in polys:
        if pts.ndim != 2 or len(pts) < 3:
            continue
        step = max(1, len(pts) // max_pts)
        b_list.append(pts[::step, :2])
    if not b_list:
        return 0.0, np.zeros((0, 2), dtype=np.float64)
    return 1.0, np.vstack(b_list)


def main() -> None:
    sb_dir = paths.DATA / "sbiad267_perturbmap"
    out_dir = paths.ANALYSES / "p4_perturbation_platforms"
    xl4 = pd.ExcelFile(sb_dir / "mmc4.xlsx")
    d_lym = pd.read_excel(xl4, sheet_name="Lymphoid quantification windows", skiprows=2)
    d_imm = pd.read_excel(xl4, sheet_name="Immune quantification per tumor", skiprows=2)
    d_lym = d_lym.dropna(subset=["lobe_id", "Gene", "size.full"]).reset_index(drop=True)
    d_lym["mouse_id"] = d_lym["lobe_id"].astype(str).map(lambda s: s.split("_")[0])
    imm_sub = d_imm[["lobe_id", "gene_cluster", "CD4.cells_per_area", "CD8.cells_per_area"]].drop_duplicates(subset=["lobe_id", "gene_cluster"])
    df = d_lym.merge(imm_sub, on=["lobe_id", "gene_cluster"], how="left")

    outcomes_spec = {
        "intratumoral_TotalT_density": (df["CD8.cells_per_area"].to_numpy(float) + df["CD4.cells_per_area"].to_numpy(float)) * 1e4,
        "intratumoral_CD4_density": df["CD4.cells_per_area"].to_numpy(float) * 1e4,
    }

    poly_lookup = {}
    for lf in sorted(glob.glob(str(sb_dir / "json" / "*Lymphoid*.json"))):
        parts = os.path.basename(lf).replace("_curated.fix.json", "").split("_")
        lobe_id = f"{parts[0]}_{parts[2]}"
        data_j = json.load(open(lf))
        feats = data_j["features"] if isinstance(data_j, dict) else data_j
        for feat in feats:
            if not isinstance(feat, dict):
                continue
            tname = str(feat.get("properties", {}).get("name", ""))
            _, b_pts = poly_area_and_boundary(feat.get("geometry", {}))
            if len(b_pts) >= 3:
                poly_lookup[(lobe_id, tname)] = b_pts

    um_per_px = 0.50
    df["orig_idx"] = np.arange(len(df), dtype=np.int64)
    df["has_poly"] = [((str(r["lobe_id"]), str(r["tag_cluster"])) in poly_lookup) for _, r in df.iterrows()]
    df_p = df[df["has_poly"]].reset_index(drop=True)

    neutral_pool = {"F8", "Cd63", "Fas", "Tnfrsf10b", "Fzd1", "Cd81", "Akt2"}
    specs = [
        ("Primary_AllNonFocalRec_7GeneCtrl", lambda g: g not in {"Tgfbr2", "Socs1"}, neutral_pool),
        ("SensA_NeutralOnlyRec_7GeneCtrl", lambda g: g in neutral_pool, neutral_pool),
        ("SensB_AllNonFocalRec_F8OnlyCtrl", lambda g: g not in {"Tgfbr2", "Socs1"}, {"F8"}),
    ]

    # Precompute pairwise boundary adjacency per lobe for 75 and 125 um
    adj_cache: dict[tuple[float, str], tuple[np.ndarray, np.ndarray]] = {}
    for radius_um in [75.0, 125.0]:
        for lobe_id, grp in df_p.groupby("lobe_id"):
            idxs = grp.index.to_numpy()
            trees = [cKDTree(poly_lookup[(str(df_p.loc[ii, "lobe_id"]), str(df_p.loc[ii, "tag_cluster"]))] * um_per_px) for ii in idxs]
            n_l = len(idxs)
            adj = np.zeros((n_l, n_l), dtype=bool)
            for a in range(n_l):
                for b in range(a + 1, n_l):
                    if float(np.min(trees[a].query(trees[b].data, k=1)[0])) <= radius_um:
                        adj[a, b] = adj[b, a] = True
            adj_cache[(radius_um, str(lobe_id))] = (idxs, adj)

    from spillover_randomization import randomization_tests
    from scipy.stats import false_discovery_control
    primary_path = out_dir / "perturbmap_inter_lesion_paracrine_spillover.csv"
    primary = pd.read_csv(primary_path)
    primary["bh_q_16"] = false_discovery_control(primary.ri_pval_clone_perm)
    primary.to_csv(primary_path, index=False)
    randomization_tests(df_p, adj_cache, outcomes_spec, neutral_pool, out_dir)
    radial = []
    for gene, group in df.groupby("Gene"):
        for region, window in [("center","0.1"), ("border","1")]:
            def total(w):
                return group["CD4.cells_per_area.window_"+w] + group["CD8.cells_per_area.window_"+w]
            changes = (total("1.1")-total(window)).groupby(group.mouse_id).mean()
            radial.extend(dict(gene=gene, from_region=region, mouse=m, exterior_minus_interior=v)
                          for m,v in changes.items())
    pd.DataFrame(radial).to_csv(out_dir / "perturbmap_radial_paired_mouse_changes.csv", index=False)
    if "--randomization-only" in sys.argv:
        return

    rows = []
    for spec_name, rec_fn, ctrl_set in specs:
        for radius_um in [75.0, 125.0]:
            for sender_ko in ["Tgfbr2", "Socs1"]:
                is_rec = np.array([rec_fn(str(g)) for g in df_p["Gene"]], dtype=bool)
                rec_g2l = {gi: li for li, gi in enumerate(np.where(is_rec)[0])}
                n_rec = len(rec_g2l)
                nt_rec = np.zeros(n_rec, dtype=np.int32)
                nc_rec = np.zeros(n_rec, dtype=np.int32)
                no_rec = np.zeros(n_rec, dtype=np.int32)
                s_treat, s_blk, s_recs = [], [], []

                for lobe_id in df_p["lobe_id"].unique():
                    idxs, adj = adj_cache[(radius_um, str(lobe_id))]
                    for loc_s, gi_s in enumerate(idxs):
                        g_s = str(df_p.loc[gi_s, "Gene"])
                        nbr_locs = np.where(adj[loc_s])[0]
                        rec_hits = [rec_g2l[idxs[nb]] for nb in nbr_locs if idxs[nb] in rec_g2l]
                        if g_s == sender_ko:
                            for rl in rec_hits: nt_rec[rl] += 1
                            s_treat.append(1); s_blk.append(str(lobe_id)); s_recs.append(np.array(rec_hits, dtype=np.int32))
                        elif g_s in ctrl_set:
                            for rl in rec_hits: nc_rec[rl] += 1
                            s_treat.append(0); s_blk.append(str(lobe_id)); s_recs.append(np.array(rec_hits, dtype=np.int32))
                        else:
                            for rl in rec_hits: no_rec[rl] += 1

                rec_sub = df_p.loc[is_rec].reset_index(drop=True)
                rec_orig = rec_sub["orig_idx"].to_numpy(dtype=np.int64)
                X_cov = np.column_stack([np.log1p(np.maximum(rec_sub["size.full"].to_numpy(float), 1.0)), no_rec.astype(float)])
                for oname, raw_y in outcomes_spec.items():
                    yv = np.log1p(np.maximum(raw_y[rec_orig], 0.0))
                    yv = (yv - np.mean(yv)) / (np.std(yv, ddof=1) + 1e-8)
                    res = fit_degree_standardized_spillover(
                        yv, nt_rec, nc_rec, no_rec, X_cov,
                        receiver_block_id=rec_sub["mouse_id"].to_numpy(str),
                        receiver_sample_id=rec_sub["mouse_id"].to_numpy(str),
                        guide_name=f"{sender_ko}_{int(radius_um)}um",
                        control_name=spec_name,
                        outcome_name=oname,
                        assignment_unit_kind="clonal_lesion",
                        exclude_mixed_other_guides=False,
                        min_units_per_arm=5,
                        min_receivers_per_arm=10,
                        sender_to_receivers=s_recs,
                        unit_is_treated=np.array(s_treat, dtype=int),
                        unit_block_id=np.array(s_blk, dtype=str),
                        n_permutations=1000,
                        seed=0,
                    )
                    rows.append({
                        "sensitivity_spec": spec_name,
                        "boundary_radius_um": radius_um,
                        "sender_ko": sender_ko,
                        "outcome": oname,
                        "evaluable": res.evaluable,
                        "n_treated_rec": res.n_receivers_treated,
                        "n_ctrl_rec": res.n_receivers_control,
                        "tau_spill_sd": round(res.theta_standardized, 4) if res.evaluable else np.nan,
                        "se": round(res.se_cluster, 4) if res.evaluable else np.nan,
                        "ci_low": round(res.ci_low, 4) if res.evaluable else np.nan,
                        "ci_high": round(res.ci_high, 4) if res.evaluable else np.nan,
                        "pval_perm": round(res.ri_pval, 4) if res.evaluable else np.nan,
                    })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_dir / "perturbmap_spillover_receiver_sensitivity.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
