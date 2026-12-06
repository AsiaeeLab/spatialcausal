#!/usr/bin/env python3
"""P7 Locked External Replication on the Independent 690,322-Cell 10x Xenium FFPE
Human Clear Cell Renal Cell Carcinoma (ccRCC) RNA+Protein Specimen (Recommended Analysis C).

Dataset provenance:
  - Public portal: https://www.10xgenomics.com/datasets/xenium-protein-ffpe-human-renal-ccrcc
  - CloudFront S3: https://cf.10xgenomics.com/samples/xenium/4.0.0/Xenium_V1_Human_Clear_Cell_Renal_Cell_Carcinoma_FFPE_Protein
  - Raw store:     $SPATIALCAUSAL_DATA_DIR/xenium_ccrcc_690k/

Locked design (frozen before outcome inspection):
  1. Compare experiment provenance against the discovery 465,534-cell Xenium RCC specimen
     (AcePix Biosciences vs Discovery Life Sciences; distinct experiment_uuid, run_start_time,
      region_area 114.12 mm^2 vs 66.01 mm^2, and RNA panel hKidney_100g 377+100=477 genes vs 377+28=405).
     Record pre-fit panel compatibility: all 5 cytotoxic state markers (GranzymeB protein, GZMB/PRF1/GZMA/CCL5 RNA),
     primary HLA-DR protein, secondary PD-L1 protein, CXCL9/CXCL10/CD274/IRF1 RNA, and CD8A/CD3E/CD45 protein bleed
     decoys are present; HLA-DRA RNA is absent from the 477-gene hKidney_100g panel (recorded explicitly before fitting).
  2. Evaluate primary frozen SpatialCausal decomposition on BOTH:
     (A) Locked discovery-matched automated lineage annotation (`locked_phase1_epithelium`: exact phase1 score_clusters
         rule on XOA RNA/protein graphclust, retaining all 630,355 cells with transcript_counts >= 10), AND
     (B) Vendor WNN neoplastic ccRCC annotation (`vendor_wnn_neoplastic_ccrcc`: 10x Genomics curated CA9+ clear-cell
         carcinoma subtypes [Hypoxic Tumor, Differentiated Proximal-Like Tumor, Growth Signaling-Enriched Tumor] as
         receivers and curated cytotoxic CD8 T cells as senders, closed with XOA endothelial/stromal/myeloid/B/plasma).
  3. Compare SpatialCausal buffered DML directly against Matched Composition-Adjusted OLS and Matched RidgeCV on the
     exact same eligible receivers, adjustment covariates, and spatial blocks.
  4. Run locked sensitivities:
     - RNA-only sender state (0.385*GZMB + 0.308*PRF1 + 0.154*GZMA + 0.154*CCL5 RNA; zero protein in sender state)
     - Exhaustion-augmented sender state (+PD-1/LAG-3) vs pure cytotoxic state
     - Full 75 um outer-ring tissue-boundary guard (excluding receivers within 75 um of the tissue hull/FOV boundary)
       vs 15 um guard, both on the common 75 um interior set and across full sets
     - Prespecified 3 x 3 radius grid: r_inner in {10, 15, 20} um x r_outer in {50, 75, 100} um.
"""
from __future__ import annotations
import os, sys, json, hashlib, tarfile, time
from pathlib import Path
import analysis_paths as paths

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("TMPDIR", os.environ.get("SPATIALCAUSAL_CACHE", "/tmp"))

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
sys.path.insert(0, str(PAPER_DIR / "package"))
OLD_PRELIM = paths.PRELIM
sys.path.append(str(OLD_PRELIM))

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, spatial as sp_spatial, stats
from sklearn.neighbors import NearestNeighbors

import common
import phase1_feasibility_annotation as p1
from spatialcausal import (
    build_neighborhood_decomposition,
    fit_joint_abundance_and_state,
    fit_sender_state_shift,
    fit_trimmed_quantile_aipw,
)

RAW_DIR = Path(os.environ.get("SPATIALCAUSAL_CCRCC2_DIR", paths.DATA / "xenium_ccrcc_690k"))
DISC_V4_DIR = Path(os.environ.get("SPATIALCAUSAL_RCC1_DIR", paths.DATA / "xenium_rcc_v4"))
OUT_DIR = paths.ANALYSES / "p7_ccrcc_690k_replication"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def compute_tissue_boundary_distance_um(xy_um: np.ndarray, bin_um: float = 25.0) -> np.ndarray:
    """Compute distance (um) of every cell to the exterior tissue boundary (including concave margin & holes)
    via a 25-um occupancy grid boundary KD-tree.
    """
    x0, y0 = float(np.min(xy_um[:, 0])), float(np.min(xy_um[:, 1]))
    gx = np.floor((xy_um[:, 0] - x0) / bin_um).astype(np.int32) + 2
    gy = np.floor((xy_um[:, 1] - y0) / bin_um).astype(np.int32) + 2
    nx, ny = int(np.max(gx)) + 3, int(np.max(gy)) + 3
    occ = np.zeros((nx, ny), dtype=bool)
    np.add.at(occ, (gx, gy), True)
    # Dilate-1 to bridge sparse 1-bin interior gaps, then find exterior boundary pixels (occupied pixels with >=1 empty 8-neighbor)
    from scipy.ndimage import binary_closing, binary_erosion
    occ_closed = binary_closing(occ, structure=np.ones((3, 3), dtype=bool))
    eroded = binary_erosion(occ_closed, structure=np.ones((3, 3), dtype=bool), border_value=0)
    b_ix, b_iy = np.where(occ_closed & (~eroded))
    if len(b_ix) == 0:
        return np.full(len(xy_um), 1000.0, dtype=np.float32)
    b_xy = np.column_stack([x0 + (b_ix - 1.5) * bin_um, y0 + (b_iy - 1.5) * bin_um])
    tree = sp_spatial.cKDTree(b_xy)
    dists, _ = tree.query(xy_um, k=1)
    return dists.astype(np.float32)


def z_pool(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mu = float(np.mean(arr[mask]))
    sd = float(np.std(arr[mask])) + 1e-6
    return ((arr - mu) / sd).astype(np.float32)


def main(joint_only=False):
    t0 = time.time()
    exp_rep = json.loads((RAW_DIR / "ccrcc_690k_experiment.xenium").read_text())
    exp_disc = json.loads((DISC_V4_DIR / "experiment.xenium").read_text()) if (DISC_V4_DIR / "experiment.xenium").exists() else {}

    cells = pd.read_parquet(RAW_DIR / "ccrcc_690k_cells.parquet")
    cg = pd.read_csv(RAW_DIR / "ccrcc_690k_cell_groups.csv")
    with tarfile.open(RAW_DIR / "ccrcc_690k_analysis.tar.gz", "r:gz") as tf:
        g_cl = pd.read_csv(tf.extractfile("analysis/clustering/gene_expression_graphclust/clusters.csv"))
        p_cl = pd.read_csv(tf.extractfile("analysis/clustering/protein_expression_graphclust/clusters.csv"))

    with h5py.File(RAW_DIR / "ccrcc_690k_cell_feature_matrix.h5", "r") as f:
        ftypes = np.array([x.decode() for x in f["matrix/features/feature_type"][:]])
        fnames = np.array([x.decode() for x in f["matrix/features/name"][:]])
        bcs = np.array([x.decode() for x in f["matrix/barcodes"][:]])
        shape = tuple(f["matrix/shape"][:])
        mat = sparse.csc_matrix((f["matrix/data"][:], f["matrix/indices"][:], f["matrix/indptr"][:]), shape=shape).T.tocsr()

    assert np.array_equal(cells["cell_id"].to_numpy(dtype=str), bcs), "Barcode order mismatch!"
    n_raw = len(bcs)

    p_idx_arr = np.where(ftypes == "Protein Expression")[0]
    p_names = [fnames[i] for i in p_idx_arr]
    p_map = {n: j for j, n in enumerate(p_names)}
    prot_log_all = np.log1p(np.maximum(mat[:, p_idx_arr].toarray().astype(np.float32), 0.0))

    g_idx_map = {fnames[i]: i for i in np.where(ftypes == "Gene Expression")[0]}
    rna_genes_all = set(g_idx_map.keys())

    # Exact discovery QC rule: transcript_counts >= 10 & finite coordinates/proteins
    tc_all = cells["transcript_counts"].to_numpy(dtype=np.float32)
    xy_all_raw = np.column_stack([cells["x_centroid"].to_numpy(dtype=np.float32), cells["y_centroid"].to_numpy(dtype=np.float32)])
    qc_mask = (
        np.isfinite(tc_all)
        & (tc_all >= 10.0)
        & np.all(np.isfinite(xy_all_raw), axis=1)
        & np.all(np.isfinite(prot_log_all), axis=1)
    )
    n_qc = int(np.sum(qc_mask))
    print(f"Loaded 2nd Xenium ccRCC specimen: {n_raw:,} raw cells -> {n_qc:,} QC-passing cells (transcript_counts >= 10).", flush=True)

    # Record pre-fit provenance and panel compatibility manifest BEFORE any model fitting!
    wanted_discovery_rnas = ["GZMB", "GZMA", "PRF1", "CCL5", "HLA-DRA", "HLA-DRB1", "CXCL9", "CXCL10", "CD8A", "CD3E", "EPCAM", "CA9", "CD274", "IRF1", "PDCD1", "LAG3"]
    present_rnas = [g for g in wanted_discovery_rnas if g in rna_genes_all]
    missing_rnas = [g for g in wanted_discovery_rnas if g not in rna_genes_all]

    provenance = {
        "discovery_specimen": {
            "dataset_slug": "xenium-protein-ffpe-human-renal-carcinoma",
            "tissue_supplier": "Discovery Life Sciences",
            "run_name": exp_disc.get("run_name", "Human FFPE Kidney"),
            "run_start_time": exp_disc.get("run_start_time", "2025-05-31T00:05:12Z"),
            "experiment_uuid": exp_disc.get("experiment_uuid", "5c53284b-cfaf-4adb-8065-047a7d6963cd"),
            "num_cells_xoa_raw": int(exp_disc.get("num_cells", 465534)),
            "num_cells_nonempty_h5ad": 465228,
            "reconciliation_note": "465,534 raw XOA cells minus 306 empty cells (fraction_empty_cells=0.00065731) equals 465,228 cells in h5ad; 453,618 pass transcript_counts >= 10.",
            "region_area_um2": float(exp_disc.get("region_area", 66006974.04)),
            "rna_targets": "377 predesigned (hMulti_v1) + 28 custom = 405 RNA",
            "protein_targets": 27,
        },
        "replication_specimen": {
            "dataset_slug": "xenium-protein-ffpe-human-renal-ccrcc",
            "s3_prefix": "https://cf.10xgenomics.com/samples/xenium/4.0.0/Xenium_V1_Human_Clear_Cell_Renal_Cell_Carcinoma_FFPE_Protein",
            "tissue_supplier": "AcePix Biosciences",
            "run_name": exp_rep["run_name"],
            "run_start_time": exp_rep["run_start_time"],
            "experiment_uuid": exp_rep["experiment_uuid"],
            "analysis_sw_version": exp_rep["analysis_sw_version"],
            "num_cells_xoa_raw": int(exp_rep["num_cells"]),
            "num_cells_qc_pass_tc10": n_qc,
            "num_cells_vendor_curated_tumor_immune_csv": int(len(cg)),
            "region_area_um2": float(exp_rep["region_area"]),
            "rna_targets": f"{exp_rep['panel_num_targets_predesigned']} predesigned ({exp_rep['panel_predesigned_id']}) + {exp_rep['panel_num_targets_custom']} custom ({exp_rep['panel_name']}) = 477 RNA",
            "protein_targets": int(exp_rep["num_protein_targets"]),
            "patient_identifiers_available": False,
            "distinct_experiment_uuids": bool(exp_rep["experiment_uuid"] != exp_disc.get("experiment_uuid", "")),
            "sha256_matrix_h5": sha256_file(RAW_DIR / "ccrcc_690k_cell_feature_matrix.h5"),
            "sha256_cells_parquet": sha256_file(RAW_DIR / "ccrcc_690k_cells.parquet"),
            "sha256_cell_groups_csv": sha256_file(RAW_DIR / "ccrcc_690k_cell_groups.csv"),
        },
        "prefit_panel_compatibility": {
            "sender_state_markers_all_5_present": True,
            "sender_state_formula": "0.35*z(GranzymeB_prot) + 0.25*z(GZMB_rna) + 0.20*z(PRF1_rna) + 0.10*z(GZMA_rna) + 0.10*z(CCL5_rna)",
            "rna_only_sender_state_formula": "(0.25*z(GZMB_rna) + 0.20*z(PRF1_rna) + 0.10*z(GZMA_rna) + 0.10*z(CCL5_rna)) / 0.65",
            "present_outcomes_and_markers": present_rnas,
            "missing_from_477_panel": missing_rnas,
            "incompatibility_note": "HLA-DRA and HLA-DRB1 mRNA were in the 28-gene custom add-on of the discovery specimen but are absent from the 100-gene hKidney_100g custom add-on; primary HLA-DR protein, PD-L1 protein, CD274 mRNA, CXCL9/CXCL10/IRF1 mRNA, and CD8A/CD3E/CD45 protein bleed decoys are all present.",
        },
    }

    # Extract needed RNA columns on QC-passing cells
    marker_union = sorted(set(p1.type_marker_union()) | set(present_rnas))
    avail_union = [g for g in marker_union if g in g_idx_map]
    u_cols = [g_idx_map[g] for g in avail_union]
    rna_counts_qc = mat[qc_mask][:, u_cols].toarray().astype(np.float32)
    tc_qc = tc_all[qc_mask]
    rna_log_qc = common.log_normalize_counts(rna_counts_qc, tc_qc).astype(np.float32)
    rna_df_qc = pd.DataFrame(rna_log_qc, columns=avail_union)
    rna_dict = {g: rna_log_qc[:, j] for j, g in enumerate(avail_union)}

    xy = xy_all_raw[qc_mask]
    p_log = prot_log_all[qc_mask]
    prot_df_qc = pd.DataFrame(p_log, columns=p_names)
    cells_qc = cells.loc[qc_mask].reset_index(drop=True)
    bcs_qc = bcs[qc_mask]
    sample_id = np.repeat("xenium_ccrcc_690k_donor2", n_qc)

    # Boundary distance (for 15 um vs 75 um full outer-ring boundary guard!)
    bdist_um = compute_tissue_boundary_distance_um(xy, bin_um=25.0)
    provenance["boundary_guard_counts"] = {
        "n_qc_all": n_qc,
        "n_interior_15um": int(np.sum(bdist_um >= 15.0)),
        "n_interior_75um": int(np.sum(bdist_um >= 75.0)),
    }

    # =========================================================================
    # ANNOTATION A: Exact locked discovery `phase1.score_clusters` rule (augmented with CA9 in tumor_epithelial
    # ONLY in a documented ccRCC-aware check; first run LITERAL unmodified `p1.score_clusters` AND vendor WNN!)
    # =========================================================================
    g_map_cl = dict(zip(g_cl["Barcode"].astype(str), g_cl["Cluster"].astype(str)))
    p_map_cl = dict(zip(p_cl["Barcode"].astype(str), p_cl["Cluster"].astype(str)))
    cl_joint = np.array([f"G{g_map_cl.get(b, 'u')}_P{p_map_cl.get(b, 'u')}" for b in bcs_qc])
    _, assign_literal = p1.score_clusters(cl_joint, rna_df_qc, prot_df_qc)
    ctypes_literal = np.array([assign_literal[str(c)] for c in cl_joint], dtype=object)

    # ANNOTATION B (Primary biological ccRCC WNN + XOA closure):
    # Uses 10x Genomics' official curated WNN cell groups for neoplastic CA9+ ccRCC tumor cells and immune lineages,
    # closed on the remaining cells via XOA RNA+protein cluster assignments (endothelial, stromal_fibroblast, non-neoplastic tubule).
    v_map = dict(zip(cg["cell_id"].astype(str), cg["group"].astype(str)))
    v_grp = np.array([v_map.get(b, "") for b in bcs_qc], dtype=object)

    wnn_tumor = {"Hypoxic Tumor", "Differentiated Proximal-Like Tumor", "Growth Signaling-Enriched Tumor"}
    wnn_cd8_t = {"Exhausted Cytotoxic T Cells", "Vascular-Localized Cytotoxic T Cells", "Cycling Exhausted T Cells"}
    wnn_other_t = {"Regulatory T Cells (Tregs)", "Memory T Cells", "Helper T Cells", "Proliferating T Cells", "Lymphatic-Associated T Cells"}
    wnn_myeloid = {"Monocyte-Derived Macrophages", "Tumor-Associated Macrophages (M2)", "Plasmacytoid Dendritic Cells (pDCs)", "Tumor-Associated Neutrophils"}
    wnn_b = {"Follicular B Cells and Interacting Tfh Cells"}
    wnn_plasma = {"Endothelial-Associated Plasma Cells"}

    ctypes_wnn = ctypes_literal.copy()
    # Non-neoplastic PanCK+ CA9- renal tubules (labelled tumor_epithelial by generic PanCK rule, or Stressed Proximal Tubule) kept distinct from neoplastic ccRCC!
    ctypes_wnn[ctypes_wnn == "tumor_epithelial"] = "renal_tubule_epithelium"
    ctypes_wnn[v_grp == "Stressed/Dedifferentiating Proximal Tubule"] = "renal_tubule_epithelium"
    ctypes_wnn[np.isin(v_grp, list(wnn_tumor))] = "tumor_epithelial"
    ctypes_wnn[np.isin(v_grp, list(wnn_cd8_t))] = "CD8_T_cell"
    ctypes_wnn[np.isin(v_grp, list(wnn_other_t))] = "other_T_cell"
    # Any remaining generic T_cell split by discovery CD8A rule
    rem_t = ctypes_wnn == "T_cell"
    cd8_prot_all = p_log[:, p_map["CD8A"]]
    cd8_rna_all = rna_dict["CD8A"]
    t_pool_any = rem_t | np.isin(ctypes_wnn, ["CD8_T_cell", "other_T_cell"])
    cd8_q25 = float(np.quantile(cd8_prot_all[t_pool_any], 0.25))
    ctypes_wnn[rem_t & ((cd8_rna_all > 0) | (cd8_prot_all > cd8_q25))] = "CD8_T_cell"
    ctypes_wnn[rem_t & ~((cd8_rna_all > 0) | (cd8_prot_all > cd8_q25))] = "other_T_cell"
    ctypes_wnn[np.isin(v_grp, list(wnn_myeloid))] = "myeloid_macrophage"
    ctypes_wnn[np.isin(v_grp, list(wnn_b))] = "B_cell"
    ctypes_wnn[np.isin(v_grp, list(wnn_plasma))] = "plasma"

    wnn_type_order = [
        "tumor_epithelial", "renal_tubule_epithelium", "CD8_T_cell", "other_T_cell",
        "myeloid_macrophage", "endothelial", "stromal_fibroblast", "B_cell", "plasma", "other_ambiguous",
    ]
    provenance["wnn_closed_lineage_counts"] = pd.Series(ctypes_wnn).value_counts().to_dict()
    provenance["literal_phase1_lineage_counts"] = pd.Series(ctypes_literal).value_counts().to_dict()
    with open(OUT_DIR / "ccrcc_690k_provenance_and_independence.json", "w") as f:
        json.dump(provenance, f, indent=2)

    print("WNN-closed lineage counts:", provenance["wnn_closed_lineage_counts"], flush=True)

    # Exposure- and outcome-BLIND baseline covariates (exact match to discovery Xenium RCC!)
    seg_dummies = pd.get_dummies(cells_qc["segmentation_method"].astype(str), drop_first=True).to_numpy(dtype=np.float64)
    X_blind_all = np.column_stack([
        np.log1p(np.maximum(cells_qc["cell_area"].to_numpy(dtype=np.float64), 1.0)),
        np.log1p(np.maximum(cells_qc["nucleus_area"].to_numpy(dtype=np.float64), 1.0)),
        np.log1p(np.maximum(tc_qc.astype(np.float64), 1.0)),
        seg_dummies,
    ])

    outcomes_all = {
        "HLA-DR_prot": p_log[:, p_map["HLA-DR"]].astype(np.float64),
        "PD-L1_prot": p_log[:, p_map["PD-L1"]].astype(np.float64),
        "CD274_rna": rna_dict["CD274"].astype(np.float64),
        "CXCL9_rna": rna_dict["CXCL9"].astype(np.float64),
        "CXCL10_rna": rna_dict["CXCL10"].astype(np.float64),
        "IRF1_rna": rna_dict["IRF1"].astype(np.float64),
        "PCNA_prot": p_log[:, p_map["PCNA"]].astype(np.float64),
        "Ki-67_prot": p_log[:, p_map["Ki-67"]].astype(np.float64),
        "NC_BLEED_CD8A_prot": p_log[:, p_map["CD8A"]].astype(np.float64),
        "NC_BLEED_CD3E_prot": p_log[:, p_map["CD3E"]].astype(np.float64),
        "NC_BLEED_CD45_prot": p_log[:, p_map["CD45"]].astype(np.float64),
    }

    # Locked sender-state definitions on CD8_T_cell pool (WNN-closed):
    is_cd8_wnn = ctypes_wnn == "CD8_T_cell"
    eff_frozen = (
        0.35 * z_pool(p_log[:, p_map["GranzymeB"]], is_cd8_wnn)
        + 0.25 * z_pool(rna_dict["GZMB"], is_cd8_wnn)
        + 0.20 * z_pool(rna_dict["PRF1"], is_cd8_wnn)
        + 0.10 * z_pool(rna_dict["GZMA"], is_cd8_wnn)
        + 0.10 * z_pool(rna_dict["CCL5"], is_cd8_wnn)
    )
    eff_rna_only = (
        (0.25 / 0.65) * z_pool(rna_dict["GZMB"], is_cd8_wnn)
        + (0.20 / 0.65) * z_pool(rna_dict["PRF1"], is_cd8_wnn)
        + (0.10 / 0.65) * z_pool(rna_dict["GZMA"], is_cd8_wnn)
        + (0.10 / 0.65) * z_pool(rna_dict["CCL5"], is_cd8_wnn)
    )
    eff_exh_aug = (
        0.70 * eff_frozen
        + 0.15 * z_pool(p_log[:, p_map["PD-1"]], is_cd8_wnn)
        + 0.15 * z_pool(p_log[:, p_map["LAG-3"]], is_cd8_wnn)
    )

    rec_wnn = ctypes_wnn == "tumor_epithelial"
    rec_wnn_idx = np.where(rec_wnn)[0]
    X_wnn = X_blind_all[rec_wnn_idx]

    decomp_primary = build_neighborhood_decomposition(
        xy, sample_id, ctypes_wnn, eff_frozen, rec_wnn,
        sender_type="CD8_T_cell", type_order=wnn_type_order, r_inner_um=15.0, r_outer_um=75.0,
    )
    decomp_rna_only = build_neighborhood_decomposition(
        xy, sample_id, ctypes_wnn, eff_rna_only, rec_wnn,
        sender_type="CD8_T_cell", type_order=wnn_type_order, r_inner_um=15.0, r_outer_um=75.0,
    )
    decomp_exh = build_neighborhood_decomposition(
        xy, sample_id, ctypes_wnn, eff_exh_aug, rec_wnn,
        sender_type="CD8_T_cell", type_order=wnn_type_order, r_inner_um=15.0, r_outer_um=75.0,
    )

    # Also literal unmodified discovery `phase1` PanCK+ epithelium sensitivity!
    is_t_lit = ctypes_literal == "T_cell"
    is_cd8_lit = is_t_lit & ((cd8_rna_all > 0) | (cd8_prot_all > float(np.quantile(cd8_prot_all[is_t_lit], 0.25))))
    fine_lit = np.where(is_cd8_lit, "CD8_T_cell", np.where(is_t_lit, "other_T_cell", ctypes_literal))
    lit_order = ["tumor_epithelial", "CD8_T_cell", "other_T_cell", "myeloid_macrophage", "endothelial", "stromal_fibroblast", "B_cell", "plasma", "other_ambiguous"]
    eff_lit = (
        0.35 * z_pool(p_log[:, p_map["GranzymeB"]], is_cd8_lit)
        + 0.25 * z_pool(rna_dict["GZMB"], is_cd8_lit)
        + 0.20 * z_pool(rna_dict["PRF1"], is_cd8_lit)
        + 0.10 * z_pool(rna_dict["GZMA"], is_cd8_lit)
        + 0.10 * z_pool(rna_dict["CCL5"], is_cd8_lit)
    )
    rec_lit = fine_lit == "tumor_epithelial"
    decomp_lit = build_neighborhood_decomposition(
        xy, sample_id, fine_lit, eff_lit, rec_lit,
        sender_type="CD8_T_cell", type_order=lit_order, r_inner_um=15.0, r_outer_um=75.0,
    )

    # =========================================================================
    # 1. JOINT DECOMPOSITION ACROSS DISPLACED REFERENCES & ESTIMATORS (DML vs Matched Ridge vs Matched OLS)
    # =========================================================================
    joint_rows = []
    for disp_ref in ["endothelial", "stromal_fibroblast", "myeloid_macrophage", "tumor_epithelial", "other_T_cell"]:
        for oname in outcomes_all:
            yv = outcomes_all[oname][rec_wnn_idx]
            for est_lbl, nmeth in [("SpatialCausal_Buffered_DML", "cv_ridge"), ("Matched_RidgeCV", "matched_ridge"), ("Matched_OLS", "matched_ols")]:
                if est_lbl != "SpatialCausal_Buffered_DML" and disp_ref != "endothelial":
                    continue
                jr = fit_joint_abundance_and_state(
                    decomp_primary, yv, X_wnn, displaced_reference=disp_ref,
                    min_ring_total=5, min_ring_senders=2, include_contact_controls=True,
                    nuisance_method=nmeth, block_size_um=500.0, n_splits=4,
                )
                joint_rows.append({
                    "annotation": "WNN_neoplastic_ccRCC",
                    "estimator": est_lbl,
                    "displaced_reference": disp_ref,
                    "outcome": oname,
                    "n_eligible": jr.n_eligible,
                    "n_clusters": jr.n_clusters,
                    "beta_state_1sd": jr.beta_state_1sd,
                    "se_state_1sd": jr.se_state_1sd,
                    "pval_state": jr.pval_state,
                    "beta_abundance_1sd": jr.beta_abundance_1sd,
                    "se_abundance_1sd": jr.se_abundance_1sd,
                    "pval_abundance": jr.pval_abundance,
                    "beta_interaction_1sd": jr.beta_interaction_1sd,
                    "pval_interaction": jr.pval_interaction,
                    "diff_state_minus_abundance": jr.diff_state_minus_abundance,
                    "se_diff": jr.se_diff,
                    "pval_diff": jr.pval_diff,
                })
    df_joint = pd.DataFrame(joint_rows)
    df_joint.to_csv(OUT_DIR / "ccrcc_690k_joint_decomposition.csv", index=False)

    bleed = np.column_stack([X_wnn] + [outcomes_all[f"NC_BLEED_{m}_prot"][rec_wnn_idx]
                                       for m in ("CD8A","CD3E","CD45")])
    fit = fit_joint_abundance_and_state(decomp_rna_only, outcomes_all["HLA-DR_prot"][rec_wnn_idx],
                                        bleed, "endothelial", n_splits=4, block_size_um=500)
    pd.DataFrame([dict(sender_score="RNA_only", receiver_adjustment="CD8A/CD3E/CD45",
                       outcome="HLA-DR_prot", n=fit.n_eligible, clusters=fit.n_clusters,
                       beta=fit.beta_state_1sd, se=fit.se_state_1sd, p=fit.pval_state)]).to_csv(
        OUT_DIR / "ccrcc_joint_receiver_bleed_sensitivity.csv", index=False)
    if joint_only:
        return

    # =========================================================================
    # 2. PRIMARY + SCORE + BOUNDARY-GUARD + ANNOTATION SENSITIVITY SUITE
    # =========================================================================
    bdist_wnn = bdist_um[rec_wnn_idx]
    elig_base = (decomp_primary.n_ring_total >= 5) & (decomp_primary.n_ring_sender >= 2) & np.isfinite(decomp_primary.ring_sender_state)
    mask_15um = elig_base & (bdist_wnn >= 15.0)
    mask_75um = elig_base & (bdist_wnn >= 75.0)

    def build_H_closed(dc, X_b):
        return np.hstack([X_b, dc.ring_composition, dc.n_ring_sender[:, None], dc.n_contact_sender[:, None], dc.contact_sender_state[:, None]])

    H_prim = build_H_closed(decomp_primary, X_wnn)
    H_rna = build_H_closed(decomp_rna_only, X_wnn)
    H_exh = build_H_closed(decomp_exh, X_wnn)
    H_lit = build_H_closed(decomp_lit, X_blind_all[rec_lit])
    elig_lit = (decomp_lit.n_ring_total >= 5) & (decomp_lit.n_ring_sender >= 2) & np.isfinite(decomp_lit.ring_sender_state)

    sens_specs = [
        ("S1_Locked_Primary_AllEligible", decomp_primary, H_prim, elig_base, rec_wnn_idx, "cv_ridge"),
        ("S2_Matched_RidgeCV_SameTarget", decomp_primary, H_prim, elig_base, rec_wnn_idx, "matched_ridge"),
        ("S3_Matched_OLS_SameTarget", decomp_primary, H_prim, elig_base, rec_wnn_idx, "matched_ols"),
        ("S4_RNA_Only_SenderState", decomp_rna_only, H_rna, elig_base, rec_wnn_idx, "cv_ridge"),
        ("S5_Exhaustion_Augmented_State", decomp_exh, H_exh, elig_base, rec_wnn_idx, "cv_ridge"),
        ("S6_Boundary_Guard_15um", decomp_primary, H_prim, mask_15um, rec_wnn_idx, "cv_ridge"),
        ("S7_Boundary_Guard_75um_FullRing", decomp_primary, H_prim, mask_75um, rec_wnn_idx, "cv_ridge"),
        ("S8_Zero_Contact_Subset", decomp_primary, H_prim[:, :-2], elig_base & (decomp_primary.n_contact_sender == 0), rec_wnn_idx, "cv_ridge"),
        ("S9_Literal_Phase1_PanCK_TubuleAndTumor", decomp_lit, H_lit, elig_lit, np.where(rec_lit)[0], "cv_ridge"),
    ]

    focal_outcomes = ["HLA-DR_prot", "PD-L1_prot", "CD274_rna", "CXCL9_rna", "CXCL10_rna", "IRF1_rna", "NC_BLEED_CD8A_prot", "NC_BLEED_CD3E_prot", "NC_BLEED_CD45_prot"]
    sens_rows = []
    for sp_name, dc, Hm, m_use, r_idx_map, meth in sens_specs:
        for oname in focal_outcomes:
            yv = outcomes_all[oname][r_idx_map][m_use]
            sh = fit_sender_state_shift(
                dc.ring_sender_state[m_use], yv, Hm[m_use], dc.xy_um[m_use], dc.sample_id[m_use],
                max_exposure_radius_um=75.0, estimand_name=sp_name, nuisance_method=meth, block_size_um=500.0, n_splits=4,
            )
            sens_rows.append({
                "specification": sp_name,
                "outcome": oname,
                "n_receivers": sh.n_eligible,
                "n_clusters": sh.n_clusters,
                "evaluable": sh.evaluable,
                "slope_1sd": round(sh.effect, 4) if sh.evaluable else np.nan,
                "se": round(sh.se, 4) if sh.evaluable else np.nan,
                "ci_low": round(sh.ci_low, 4) if sh.evaluable else np.nan,
                "ci_high": round(sh.ci_high, 4) if sh.evaluable else np.nan,
                "pval": sh.pval if sh.evaluable else np.nan,
                "raw_slope": round(sh.raw_slope, 4) if np.isfinite(sh.raw_slope) else np.nan,
                "exposure_sd": round(sh.exposure_sd, 4) if np.isfinite(sh.exposure_sd) else np.nan,
                "outcome_sd": round(sh.outcome_sd, 4) if np.isfinite(sh.outcome_sd) else np.nan,
                "oof_R2_exp_on_H": round(sh.residual_exposure_r2, 4) if np.isfinite(sh.residual_exposure_r2) else np.nan,
            })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_DIR / "ccrcc_690k_primary_and_sensitivities.csv", index=False)

    # =========================================================================
    # 3. PRESPECIFIED 3 x 3 RADIUS GRID: (10, 15, 20 um) x (50, 75, 100 um)
    # =========================================================================
    grid_rows = []
    for r_in in (10.0, 15.0, 20.0):
        for r_out in (50.0, 75.0, 100.0):
            dc_g = build_neighborhood_decomposition(
                xy, sample_id, ctypes_wnn, eff_frozen, rec_wnn,
                sender_type="CD8_T_cell", type_order=wnn_type_order, r_inner_um=r_in, r_outer_um=r_out,
            )
            # Require complete observed outer ring (bdist >= r_out) as well as all-eligible comparison!
            for bguard_lbl, bg_min in [("all_eligible", 0.0), ("complete_outer_ring_interior", r_out)]:
                m_g = (dc_g.n_ring_total >= 5) & (dc_g.n_ring_sender >= 2) & np.isfinite(dc_g.ring_sender_state) & (bdist_wnn >= bg_min)
                Hg = build_H_closed(dc_g, X_wnn)
                for oname in ["HLA-DR_prot", "PD-L1_prot", "CXCL9_rna", "CXCL10_rna", "NC_BLEED_CD8A_prot", "NC_BLEED_CD3E_prot"]:
                    sh_g = fit_sender_state_shift(
                        dc_g.ring_sender_state[m_g], outcomes_all[oname][rec_wnn_idx][m_g], Hg[m_g],
                        dc_g.xy_um[m_g], dc_g.sample_id[m_g],
                        max_exposure_radius_um=r_out, nuisance_method="cv_ridge", block_size_um=500.0, n_splits=4,
                    )
                    grid_rows.append({
                        "r_inner_um": r_in,
                        "r_outer_um": r_out,
                        "boundary_guard": bguard_lbl,
                        "outcome": oname,
                        "n_receivers": sh_g.n_eligible,
                        "evaluable": sh_g.evaluable,
                        "slope_1sd": round(sh_g.effect, 4) if sh_g.evaluable else np.nan,
                        "se": round(sh_g.se, 4) if sh_g.evaluable else np.nan,
                        "ci_low": round(sh_g.ci_low, 4) if sh_g.evaluable else np.nan,
                        "ci_high": round(sh_g.ci_high, 4) if sh_g.evaluable else np.nan,
                        "pval": sh_g.pval if sh_g.evaluable else np.nan,
                    })
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(OUT_DIR / "ccrcc_690k_radius_grid_3x3.csv", index=False)

    print(f"\n=== 2ND SPECIMEN (690k ccRCC) PRIMARY & SENSITIVITIES ({time.time()-t0:.1f}s) ===", flush=True)
    print(df_sens[df_sens["outcome"].isin(["HLA-DR_prot", "PD-L1_prot", "CXCL9_rna", "CXCL10_rna", "NC_BLEED_CD8A_prot", "NC_BLEED_CD3E_prot"])][
        ["specification", "outcome", "n_receivers", "slope_1sd", "se", "ci_low", "ci_high", "pval"]
    ].to_string(index=False), flush=True)

    print("\n=== 2ND SPECIMEN JOINT DECOMPOSITION (HLA-DR, PD-L1, CXCL9, CXCL10, CD8A bleed) ===", flush=True)
    print(df_joint[df_joint["outcome"].isin(["HLA-DR_prot", "PD-L1_prot", "CXCL9_rna", "CXCL10_rna", "NC_BLEED_CD8A_prot"])].to_string(index=False), flush=True)

    print("\n=== 2ND SPECIMEN 3x3 RADIUS GRID (HLA-DR_prot & NC_BLEED_CD8A_prot) ===", flush=True)
    print(df_grid[df_grid["outcome"].isin(["HLA-DR_prot", "NC_BLEED_CD8A_prot"])].to_string(index=False), flush=True)


if __name__ == "__main__":
    main(joint_only="--joint-only" in sys.argv)
