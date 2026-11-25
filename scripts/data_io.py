"""Self-contained AnnData/HDF5 loaders and spatial cohort preprocessing helpers."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

SEED = 0
MIN_TRANSCRIPTS = 10

TYPE_ORDER = [
    "tumor_epithelial",
    "T_cell",
    "myeloid_macrophage",
    "endothelial",
    "stromal_fibroblast",
    "B_cell",
    "plasma",
    "other_ambiguous",
]

XENIUM_CELL_TYPE_MARKERS = {
    "tumor_epithelial": {
        "protein": ["PanCK", "E-Cadherin", "Beta-catenin", "PTEN"],
        "rna": ["EPCAM", "CDH1", "KRT8", "KRT18", "KRT7", "MUC1", "CA4", "AQP2", "UMOD"],
    },
    "T_cell": {
        "protein": ["CD3E", "CD8A", "CD4", "GranzymeB", "PD-1", "LAG-3"],
        "rna": ["CD3D", "CD3E", "CD3G", "TRAC", "CD8A", "CD4", "GZMB", "GZMA", "NKG7", "PDCD1", "LAG3"],
    },
    "myeloid_macrophage": {
        "protein": ["CD68", "CD163", "CD11c", "HLA-DR", "VISTA", "CD16"],
        "rna": ["CD68", "CD163", "ITGAX", "HLA-DRA", "HLA-DRB1", "ADGRE1", "AIF1", "FCGR3A", "FCGR1A", "VSIR"],
    },
    "endothelial": {
        "protein": ["CD31"],
        "rna": ["PECAM1", "VWF", "ACKR1", "ERG", "SOX17", "SOX18", "ADGRL4"],
    },
    "stromal_fibroblast": {
        "protein": ["alphaSMA", "Vimentin"],
        "rna": ["ACTA2", "VIM", "COL5A2", "THY1", "PDGFRA", "PDGFRB", "DPT", "ASPN", "FBN1", "TNC"],
    },
    "B_cell": {
        "protein": ["CD20"],
        "rna": ["MS4A1", "CD79A", "BANK1", "CD19", "TCL1A", "TNFRSF13B"],
    },
    "plasma": {
        "protein": ["CD138"],
        "rna": ["SDC1", "MZB1", "PRDM1", "TNFRSF17", "TENT5C", "DERL3", "FKBP11"],
    },
}

COSMX_TYPE_ORDER = [
    "tumor_epithelial",
    "T_cell",
    "myeloid_macrophage",
    "endothelial",
    "stromal_fibroblast",
    "B_cell",
    "other_ambiguous",
]

COSMX_ANNOTATION_MARKERS = {
    "tumor_epithelial": {
        "rna": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "CDH1", "MUC1"],
        "protein": ["EpCAM", "Channel-PanCK", "Beta-catenin", "Her2", "EGFR"],
    },
    "T_cell": {
        "rna": ["CD3D", "CD3E", "CD3G", "TRAC", "CD8A", "CD4", "NKG7", "GZMB", "GZMA"],
        "protein": ["CD3", "CD8", "CD4", "GZMA", "GZMB", "PD-1"],
    },
    "myeloid_macrophage": {
        "rna": ["CD68", "CD163", "LYZ", "AIF1", "ITGAX", "FCGR3A", "HLA-DRA", "HLA-DRB1"],
        "protein": ["CD68", "CD163", "CD11b", "CD11c", "CD14", "CD16", "HLA-DR"],
    },
    "endothelial": {
        "rna": ["PECAM1", "VWF", "KDR", "CLDN5", "ERG"],
        "protein": ["CD31", "CD34"],
    },
    "stromal_fibroblast": {
        "rna": ["VIM", "ACTA2", "COL1A1", "COL1A2", "COL3A1", "DCN", "FAP"],
        "protein": ["Vimentin", "SMA", "Fibronectin"],
    },
    "B_cell": {
        "rna": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1"],
        "protein": ["CD20", "CD19", "IgD"],
    },
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def configure_runtime_env() -> None:
    tmp_dir = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(tmp_dir / "mplconfig"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)


def resolve_dirs(
    data_dir: str | Path | None = None,
    analyses_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    root = repo_root()
    d_dir = Path(data_dir or os.environ.get("DATA_DIR") or (root / "data")).expanduser().resolve()
    a_dir = Path(analyses_dir or os.environ.get("ANALYSES_DIR") or (root / "analyses")).expanduser().resolve()
    f_dir = Path(figures_dir or os.environ.get("FIGURES_DIR") or (root / "figures")).expanduser().resolve()
    return d_dir, a_dir, f_dir


def _decode_array(values) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def _read_categorical(group: h5py.Group) -> pd.Categorical:
    cats = _decode_array(group["categories"][:])
    codes = group["codes"][:]
    values = [cats[c] if c >= 0 else np.nan for c in codes]
    return pd.Categorical(values, categories=cats)


def read_obs_frame(path: Path) -> pd.DataFrame:
    with h5py.File(path, "r") as h5:
        obs = h5["obs"]
        index = _decode_array(obs["_index"][:])
        data = {}
        for key in obs.keys():
            if key == "_index":
                continue
            obj = obs[key]
            if isinstance(obj, h5py.Group) and {"categories", "codes"}.issubset(obj.keys()):
                data[key] = _read_categorical(obj)
            elif isinstance(obj, h5py.Dataset):
                arr = obj[:]
                data[key] = _decode_array(arr) if arr.dtype.kind in {"S", "O"} else arr
        return pd.DataFrame(data, index=index)


def read_var_names(path: Path, var_key: str = "var") -> list[str]:
    with h5py.File(path, "r") as h5:
        return _decode_array(h5[var_key]["_index"][:])


def read_obsm(path: Path, key: str) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        return h5["obsm"][key][:].astype(np.float32)


def read_matrix(path: Path, columns: Iterable[str] | None = None, matrix_key: str = "X") -> tuple[np.ndarray, list[str]]:
    var_key = "raw/var" if matrix_key.startswith("raw/") else "var"
    var_names = read_var_names(path, var_key=var_key)
    with h5py.File(path, "r") as h5:
        x = h5[matrix_key]
        if columns is None:
            return x[:].astype(np.float32), var_names
        col_list = [c for c in columns if c in var_names]
        if not col_list:
            return np.zeros((x.shape[0], 0), dtype=np.float32), []
        col_idx = np.array([var_names.index(c) for c in col_list], dtype=int)
        order = np.argsort(col_idx)
        mat_sorted = x[:, col_idx[order]].astype(np.float32)
        inv = np.argsort(order)
        return mat_sorted[:, inv], col_list


def log_normalize_counts(counts: np.ndarray, totals: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    totals = np.asarray(totals, dtype=np.float32)
    scale = np.divide(target_sum, totals, out=np.zeros_like(totals, dtype=np.float32), where=totals > 0)
    nonnegative = np.clip(counts.astype(np.float32), 0, None)
    return np.log1p(nonnegative * scale[:, None]).astype(np.float32)


def zscore_columns(frame: pd.DataFrame) -> pd.DataFrame:
    means = frame.mean(axis=0)
    stds = frame.std(axis=0).replace(0, np.nan)
    return (frame - means) / stds


def preprocess_xenium_rcc(data_dir: Path, analyses_dir: Path) -> Path:
    """Build QC-filtered Xenium RCC arrays and cluster-derived lineage annotations."""
    genes_h5 = data_dir / "xenium_rcc_genes.h5ad"
    prot_h5 = data_dir / "xenium_rcc_proteins.h5ad"
    if not genes_h5.exists() or not prot_h5.exists():
        raise FileNotFoundError(
            f"Missing Xenium RCC HDF5 files in {data_dir}. Run scripts/00_download_data.py first."
        )

    out_dir = analyses_dir / "preprocessed"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "p1_analysis_arrays.npz"
    ann_path = out_dir / "p1_cell_annotations.csv.gz"

    gene_obs = read_obs_frame(genes_h5)
    prot_obs = read_obs_frame(prot_h5)
    if not np.array_equal(gene_obs["cell_id"].to_numpy(), prot_obs["cell_id"].to_numpy()):
        raise RuntimeError("Xenium gene and protein cell_id ordering mismatch.")

    spatial_all = read_obsm(genes_h5, "spatial")
    pcs_all = read_obsm(genes_h5, "X_pca")
    protein_raw_all, protein_names = read_matrix(prot_h5, None, matrix_key="X")
    protein_log_all = np.log1p(np.clip(protein_raw_all, 0, None)).astype(np.float32)
    transcript_counts = gene_obs["transcript_counts"].to_numpy(dtype=np.float32)

    qc_mask = (
        np.isfinite(transcript_counts)
        & (transcript_counts >= MIN_TRANSCRIPTS)
        & np.all(np.isfinite(spatial_all), axis=1)
        & np.all(np.isfinite(protein_log_all), axis=1)
    )

    marker_genes = sorted({g for spec in XENIUM_CELL_TYPE_MARKERS.values() for g in spec["rna"]})
    rna_counts_all, rna_names = read_matrix(genes_h5, marker_genes, matrix_key="raw/X")
    rna_log_all = log_normalize_counts(rna_counts_all, transcript_counts)

    cluster_labels = gene_obs.loc[qc_mask, "rna_cluster"].astype(str).to_numpy()
    rna_log = pd.DataFrame(rna_log_all[qc_mask], columns=rna_names)
    protein_log = pd.DataFrame(protein_log_all[qc_mask], columns=protein_names)

    cluster_index = pd.Index(cluster_labels, name="cluster")
    rna_z = zscore_columns(rna_log.groupby(cluster_index).mean())
    protein_z = zscore_columns(protein_log.groupby(cluster_index).mean())

    assignments: dict[str, str] = {}
    for cluster in rna_z.index.astype(str):
        scores = {}
        for cell_type, spec in XENIUM_CELL_TYPE_MARKERS.items():
            pieces = []
            pm = [m for m in spec["protein"] if m in protein_z.columns]
            rm = [m for m in spec["rna"] if m in rna_z.columns]
            if pm:
                pieces.append(float(protein_z.loc[cluster, pm].mean()))
            if rm:
                pieces.append(float(rna_z.loc[cluster, rm].mean()))
            scores[cell_type] = float(np.nanmean(pieces)) if pieces else np.nan
        ordered = sorted(scores.items(), key=lambda kv: (-np.inf if np.isnan(kv[1]) else kv[1]), reverse=True)
        best_type, best_score = ordered[0]
        second_score = ordered[1][1] if len(ordered) > 1 else np.nan
        margin = best_score - second_score if np.isfinite(second_score) else np.nan
        assigned = best_type
        if (not np.isfinite(best_score)) or best_score < 0.15 or (np.isfinite(margin) and margin < 0.05):
            assigned = "other_ambiguous"
        assignments[str(cluster)] = assigned

    cell_types = np.array([assignments[str(c)] for c in cluster_labels], dtype=str)
    spatial = spatial_all[qc_mask].astype(np.float32)
    pcs = pcs_all[qc_mask].astype(np.float32)
    qc_obs = gene_obs.loc[qc_mask]

    annotations = pd.DataFrame(
        {
            "cell_id": qc_obs["cell_id"].to_numpy(),
            "rna_cluster": cluster_labels,
            "annotated_type": cell_types,
            "x": spatial[:, 0],
            "y": spatial[:, 1],
            "transcript_counts": qc_obs["transcript_counts"].to_numpy(),
            "cell_area": qc_obs["cell_area"].to_numpy(),
            "nucleus_area": qc_obs["nucleus_area"].to_numpy(),
            "segmentation_method": qc_obs["segmentation_method"].astype(str).to_numpy(),
        },
        index=qc_obs.index.astype(str),
    )
    annotations.to_csv(ann_path, index=True, index_label="obs_index", compression="gzip")
    np.savez_compressed(
        npz_path,
        qc_mask=qc_mask,
        pcs=pcs,
        spatial=spatial,
        cell_types=cell_types,
        cluster_labels=cluster_labels,
        protein_log=protein_log.to_numpy(dtype=np.float32),
        protein_names=np.asarray(protein_names),
    )
    return out_dir


def load_xenium_phase1(data_dir: Path, analyses_dir: Path) -> tuple[np.lib.npyio.NpzFile, pd.DataFrame, dict[str, int]]:
    pre_dir = analyses_dir / "preprocessed"
    npz_path = pre_dir / "p1_analysis_arrays.npz"
    ann_path = pre_dir / "p1_cell_annotations.csv.gz"
    if not npz_path.exists() or not ann_path.exists():
        preprocess_xenium_rcc(data_dir, analyses_dir)
    bundle = np.load(npz_path, allow_pickle=False)
    annotations = pd.read_csv(ann_path, index_col=0)
    protein_names = [str(x) for x in bundle["protein_names"]]
    protein_idx = {p: i for i, p in enumerate(protein_names)}
    return bundle, annotations, protein_idx


@dataclass
class CosMxData:
    obs: pd.DataFrame
    spatial: np.ndarray
    pcs: np.ndarray
    protein_raw: np.ndarray
    protein_log: np.ndarray
    protein_names: list[str]
    protein_idx: dict[str, int]
    rna_log: pd.DataFrame
    gene_names: list[str]


def read_csr_columns(path: Path, group_key: str, requested: list[str], chunk_rows: int = 2048) -> pd.DataFrame:
    gene_names = read_var_names(path)
    present = [g for g in requested if g in gene_names]
    if not present:
        with h5py.File(path, "r") as h5:
            n = int(h5[group_key].attrs["shape"][0])
        return pd.DataFrame(index=np.arange(n))
    col_idx = np.array([gene_names.index(g) for g in present], dtype=np.int32)
    with h5py.File(path, "r") as h5:
        group = h5[group_key]
        n_obs, n_var = (int(x) for x in group.attrs["shape"])
        out = np.zeros((n_obs, len(present)), dtype=np.float32)
        col_map = np.full(n_var, -1, dtype=np.int32)
        col_map[col_idx] = np.arange(len(present), dtype=np.int32)
        indptr = group["indptr"][:]
        data_ds = group["data"]
        idx_ds = group["indices"]
        for start in range(0, n_obs, chunk_rows):
            end = min(n_obs, start + chunk_rows)
            left, right = int(indptr[start]), int(indptr[end])
            if right <= left:
                continue
            cols = idx_ds[left:right]
            vals = data_ds[left:right]
            local_counts = np.diff(indptr[start : end + 1])
            rows = np.repeat(np.arange(end - start, dtype=np.int32), local_counts)
            mapped = col_map[cols]
            hit = mapped >= 0
            if np.any(hit):
                out[start + rows[hit], mapped[hit]] = vals[hit]
    return pd.DataFrame(out, columns=present)


def load_cosmx(data_dir: Path) -> CosMxData:
    path = data_dir / "cosmx_breast_compact.h5ad"
    if not path.exists():
        raise FileNotFoundError(f"Missing CosMx dataset: {path}")
    obs = read_obs_frame(path)
    genes = sorted({g for spec in COSMX_ANNOTATION_MARKERS.values() for g in spec["rna"]} | {"CD274", "PDCD1"})
    rna_log = read_csr_columns(path, "X", genes)
    rna_log.index = obs.index
    gene_names = read_var_names(path)
    with h5py.File(path, "r") as h5:
        pcs = h5["obsm"]["X_pca"][:].astype(np.float32)
        protein_raw = h5["obsm"]["protein"][:].astype(np.float32)
        protein_names = _decode_array(h5["uns"]["protein_names"][:])
    protein_log = np.log1p(np.clip(protein_raw, 0, None)).astype(np.float32)
    spatial = np.column_stack([obs["x"].to_numpy(dtype=np.float32), obs["y"].to_numpy(dtype=np.float32)])
    return CosMxData(
        obs=obs,
        spatial=spatial,
        pcs=pcs,
        protein_raw=protein_raw,
        protein_log=protein_log,
        protein_names=protein_names,
        protein_idx={p: i for i, p in enumerate(protein_names)},
        rna_log=rna_log,
        gene_names=gene_names,
    )


def annotate_cosmx_cells(data: CosMxData) -> np.ndarray:
    rna_cols = sorted({g for spec in COSMX_ANNOTATION_MARKERS.values() for g in spec["rna"] if g in data.rna_log.columns})
    prot_cols = sorted({p for spec in COSMX_ANNOTATION_MARKERS.values() for p in spec["protein"] if p in data.protein_idx})
    rna = data.rna_log[rna_cols]
    protein = pd.DataFrame(
        data.protein_log[:, [data.protein_idx[p] for p in prot_cols]],
        columns=prot_cols,
        index=data.obs.index,
    )
    km = MiniBatchKMeans(n_clusters=30, random_state=SEED, n_init=10, batch_size=4096, max_iter=220)
    clusters = km.fit_predict(data.pcs[:, : min(30, data.pcs.shape[1])]).astype(int)
    c_idx = pd.Index(clusters, name="cluster")
    rna_z = zscore_columns(rna.groupby(c_idx).mean())
    prot_z = zscore_columns(protein.groupby(c_idx).mean())

    assignments: dict[int, str] = {}
    for cluster in sorted(np.unique(clusters)):
        scores = {}
        for ct, spec in COSMX_ANNOTATION_MARKERS.items():
            pieces = []
            rm = [g for g in spec["rna"] if g in rna_z.columns]
            pm = [p for p in spec["protein"] if p in prot_z.columns]
            if rm:
                pieces.append(float(rna_z.loc[cluster, rm].mean()))
            if pm:
                pieces.append(float(prot_z.loc[cluster, pm].mean()))
            scores[ct] = float(np.nanmean(pieces)) if pieces else np.nan
        ordered = sorted(scores.items(), key=lambda kv: (-999.0 if not np.isfinite(kv[1]) else kv[1]), reverse=True)
        best_type, best_score = ordered[0]
        second_score = ordered[1][1] if len(ordered) > 1 else np.nan
        margin = float(best_score - second_score) if np.isfinite(second_score) else np.nan
        assigned = best_type
        if (not np.isfinite(best_score)) or best_score <= 0.05 or (np.isfinite(margin) and margin <= 0.03):
            assigned = "other_ambiguous"
        assignments[int(cluster)] = assigned
    return np.array([assignments[int(c)] for c in clusters], dtype=str)
