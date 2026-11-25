"""SpatialCausal 2.1: Spatially buffered cross-fitting and specimen-aware variance estimation.

Enforces strict physical separation between nuisance-training and evaluation observations
so that shared sender neighborhoods and mesoscale spatial autocorrelation cannot leak across folds.
Never falls back to shuffled cell folds unless explicitly requested for diagnostic comparison.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True, slots=True)
class BufferedFold:
    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    purged_count: int
    min_train_test_dist_um: float


@dataclass(frozen=True, slots=True)
class SpatialCVPlan:
    mode: str  # "biological_specimen", "buffered_spatial_blocks", or "random_cell_kfold"
    folds: tuple[BufferedFold, ...]
    cluster_ids: np.ndarray
    n_clusters: int
    buffer_um: float
    abstained_reason: str | None = None

    @property
    def evaluable(self) -> bool:
        return self.abstained_reason is None and len(self.folds) >= 2


def assign_spatial_blocks(
    xy_um: np.ndarray,
    sample_id: np.ndarray,
    block_size_um: float = 500.0,
    offset_um: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Assign each observation to a contiguous physical block nested within biological sample_id."""
    xy_um = np.asarray(xy_um, dtype=np.float64)
    sample_id = np.asarray(sample_id).astype(str)
    out = np.empty(len(xy_um), dtype=object)
    ox, oy = float(offset_um[0]), float(offset_um[1])
    for s in np.unique(sample_id):
        m = sample_id == s
        xs = xy_um[m, 0] + ox
        ys = xy_um[m, 1] + oy
        bx = np.floor((xs - np.min(xy_um[m, 0])) / max(block_size_um, 1e-6)).astype(np.int64)
        by = np.floor((ys - np.min(xy_um[m, 1])) / max(block_size_um, 1e-6)).astype(np.int64)
        out[m] = np.array([f"{s}::b{ix}_{iy}" for ix, iy in zip(bx, by)], dtype=object)
    return out


def build_buffered_spatial_cv(
    xy_um: np.ndarray,
    sample_id: np.ndarray,
    max_exposure_radius_um: float,
    extra_buffer_um: float = 50.0,
    block_size_um: float = 500.0,
    n_splits: int = 4,
    min_train_per_fold: int = 100,
    min_test_per_fold: int = 30,
    partition_mode: str = "interleaved_2d",
) -> SpatialCVPlan:
    """Build specimen-grouped or physically buffered spatial cross-fitting folds.

    - If >= 3 distinct biological samples exist with adequate support, splits by whole biological sample
      (zero cross-specimen sender sharing by construction).
    - Otherwise partitions into contiguous spatial macro-blocks (using 2D spatially balanced interleaving
      `"interleaved_2d"` by default so every fold spans full tissue gradients, or `"strip_1d"` legacy strips)
      and PURGES every training cell within `buffer_um = 2 * max_exposure_radius_um + extra_buffer_um`
      of any test cell in the same sample, guaranteeing zero shared senders (`dist > 2 * r_max`).
    - Never falls back to random cell-level KFold; returns machine-readable `abstained_reason` on failure.
    """
    xy_um = np.asarray(xy_um, dtype=np.float64)
    sample_id = np.asarray(sample_id).astype(str)
    n = len(xy_um)
    buffer_um = float(2.0 * max_exposure_radius_um + extra_buffer_um)
    cluster_ids = assign_spatial_blocks(xy_um, sample_id, block_size_um=block_size_um)
    uniq_samples, sample_counts = np.unique(sample_id, return_counts=True)

    # Case 1: Multiple independent biological specimens (>= 3)
    if len(uniq_samples) >= 3 and np.sum(sample_counts >= min_test_per_fold) >= 3:
        order = np.argsort(-sample_counts)
        ordered_samples = uniq_samples[order]
        k = min(n_splits, len(ordered_samples))
        fold_buckets = [ordered_samples[j::k] for j in range(k)]
        folds = []
        for fid, test_samps in enumerate(fold_buckets):
            te_mask = np.isin(sample_id, test_samps)
            tr_idx = np.where(~te_mask)[0]
            te_idx = np.where(te_mask)[0]
            if len(tr_idx) < min_train_per_fold or len(te_idx) < min_test_per_fold:
                return SpatialCVPlan(
                    mode="biological_specimen",
                    folds=(),
                    cluster_ids=sample_id,
                    n_clusters=len(uniq_samples),
                    buffer_um=buffer_um,
                    abstained_reason=f"specimen_fold_{fid}_underpowered:train={len(tr_idx)},test={len(te_idx)}",
                )
            folds.append(BufferedFold(fid, tr_idx, te_idx, purged_count=0, min_train_test_dist_um=float("inf")))
        return SpatialCVPlan(
            mode="biological_specimen",
            folds=tuple(folds),
            cluster_ids=sample_id,
            n_clusters=len(uniq_samples),
            buffer_um=buffer_um,
            abstained_reason=None,
        )

    # Case 2: Single or 2 specimens -> spatially buffered macro-blocks with hard physical buffer purge!
    uniq_blocks = np.unique(cluster_ids)
    if len(uniq_blocks) < max(3, n_splits):
        return SpatialCVPlan(
            mode="buffered_spatial_blocks",
            folds=(),
            cluster_ids=cluster_ids,
            n_clusters=len(uniq_blocks),
            buffer_um=buffer_um,
            abstained_reason=f"insufficient_spatial_blocks:n_blocks={len(uniq_blocks)},required={max(3, n_splits)}",
        )

    k = min(n_splits, len(uniq_blocks))
    if partition_mode == "interleaved_2d":
        # Spatially balanced 2D block assignment so every fold spans tissue-wide gradients without extrapolation shift
        block_fold_map: dict[str, int] = {}
        for b in uniq_blocks:
            parts = str(b).split("::b")[-1].split("_")
            ix, iy = int(parts[0]), int(parts[1])
            block_fold_map[str(b)] = (ix + 2 * iy) % k
        block_groups = [np.array([b for b in uniq_blocks if block_fold_map[str(b)] == fid], dtype=object) for fid in range(k)]
        # Fallback if a small irregular tissue leaves a bucket empty
        if any(len(bg) == 0 for bg in block_groups):
            block_xy = np.array([np.mean(xy_um[cluster_ids == b], axis=0) for b in uniq_blocks])
            primary = block_xy[:, 0] if np.ptp(block_xy[:, 0]) >= np.ptp(block_xy[:, 1]) else block_xy[:, 1]
            ordered = uniq_blocks[np.argsort(primary)]
            block_groups = [ordered[fid::k] for fid in range(k)]
    else:
        # Legacy 1D contiguous spatial strips (`strip_1d`)
        block_xy = np.array([np.mean(xy_um[cluster_ids == b], axis=0) for b in uniq_blocks])
        span_x = np.ptp(block_xy[:, 0])
        span_y = np.ptp(block_xy[:, 1])
        primary_coord = block_xy[:, 0] if span_x >= span_y else block_xy[:, 1]
        ordered_blocks = uniq_blocks[np.argsort(primary_coord)]
        block_groups = list(np.array_split(ordered_blocks, k))

    folds = []
    for fid, test_blks in enumerate(block_groups):
        te_mask = np.isin(cluster_ids, test_blks)
        te_idx = np.where(te_mask)[0]
        cand_tr_mask = ~te_mask

        # Purge any training observation within `buffer_um` of ANY test observation in the same sample!
        purge_mask = np.zeros(n, dtype=bool)
        min_dist_obs = float("inf")
        for s in np.unique(sample_id[te_idx]):
            s_te = te_idx[sample_id[te_idx] == s]
            s_tr = np.where(cand_tr_mask & (sample_id == s))[0]
            if len(s_te) == 0 or len(s_tr) == 0:
                continue
            nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree").fit(xy_um[s_te])
            dists, _ = nn.kneighbors(xy_um[s_tr])
            d_min = dists[:, 0]
            too_close = d_min <= buffer_um
            purge_mask[s_tr[too_close]] = True
            kept_d = d_min[~too_close]
            if len(kept_d) > 0:
                min_dist_obs = min(min_dist_obs, float(np.min(kept_d)))

        tr_idx = np.where(cand_tr_mask & (~purge_mask))[0]
        purged_n = int(np.sum(purge_mask))
        if len(tr_idx) < min_train_per_fold or len(te_idx) < min_test_per_fold:
            return SpatialCVPlan(
                mode="buffered_spatial_blocks",
                folds=(),
                cluster_ids=cluster_ids,
                n_clusters=len(uniq_blocks),
                buffer_um=buffer_um,
                abstained_reason=f"buffered_fold_{fid}_underpowered_after_purge:train={len(tr_idx)},test={len(te_idx)},purged={purged_n}",
            )
        folds.append(BufferedFold(fid, tr_idx, te_idx, purged_count=purged_n, min_train_test_dist_um=min_dist_obs))

    return SpatialCVPlan(
        mode="buffered_spatial_blocks",
        folds=tuple(folds),
        cluster_ids=cluster_ids,
        n_clusters=len(uniq_blocks),
        buffer_um=buffer_um,
        abstained_reason=None,
    )


def cluster_robust_covariance(psi_matrix: np.ndarray, cluster_ids: np.ndarray) -> np.ndarray:
    """Liang-Zeger / Cameron-Gelbach-Miller cluster-robust covariance of mean influence scores."""
    psi = np.asarray(psi_matrix, dtype=np.float64)
    if psi.ndim == 1:
        psi = psi[:, None]
    n, p = psi.shape
    centered = psi - np.mean(psi, axis=0, keepdims=True)
    uniq, inv = np.unique(np.asarray(cluster_ids).astype(str), return_inverse=True)
    G = len(uniq)
    if G < 2:
        return np.full((p, p), np.nan, dtype=np.float64)
    cluster_sums = np.zeros((G, p), dtype=np.float64)
    for j in range(p):
        cluster_sums[:, j] = np.bincount(inv, weights=centered[:, j], minlength=G)
    dof_scale = G / float(G - 1)
    cov = dof_scale * (cluster_sums.T @ cluster_sums) / float(n * n)
    return cov


def shifted_spatial_block_covariance(
    psi_matrix: np.ndarray,
    xy_um: np.ndarray,
    sample_id: np.ndarray,
    block_size_um: float = 500.0,
) -> tuple[np.ndarray, int]:
    """Multi-offset half-shifted spatial block covariance (discrete 2D spatial Bartlett / Conley kernel).

    When >= 3 distinct biological specimens exist, clusters strictly at the specimen level.
    Otherwise averages Liang-Zeger covariances over four half-shifted macro-block tilings of width
    `1.5 * block_size_um` so pairs separated across arbitrary block borders receive positive weight,
    returning `(cov_matrix, effective_clusters)`.
    """
    sample_arr = np.asarray(sample_id).astype(str)
    uniq_s = np.unique(sample_arr)
    if len(uniq_s) >= 3:
        return cluster_robust_covariance(psi_matrix, sample_arr), int(len(uniq_s))

    macro_b = float(block_size_um) * 1.5
    half = 0.5 * macro_b
    covs = []
    min_g = None
    for ox, oy in ((0.0, 0.0), (half, 0.0), (0.0, half), (half, half)):
        cids = assign_spatial_blocks(xy_um, sample_arr, block_size_um=macro_b, offset_um=(ox, oy))
        g = len(np.unique(cids))
        if g >= 2:
            covs.append(cluster_robust_covariance(psi_matrix, cids))
            min_g = g if min_g is None else min(min_g, g)
    if not covs:
        cids0 = assign_spatial_blocks(xy_um, sample_arr, block_size_um=block_size_um)
        return cluster_robust_covariance(psi_matrix, cids0), int(len(np.unique(cids0)))
    return np.mean(covs, axis=0), int(min_g or 2)
