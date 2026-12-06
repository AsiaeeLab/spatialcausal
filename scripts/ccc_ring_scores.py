"""Rebuild ligand–receptor scores from cells with an explicit physical annulus."""
from pathlib import Path
import hashlib
import analysis_paths as paths
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import roc_auc_score


def rng_for(platform, key):
    digest = hashlib.sha256(f"{platform}||{key}".encode()).hexdigest()
    return np.random.default_rng(int(digest[:8], 16) % 100000)


def load_cells(root, cohort, genes):
    import anndata
    data = paths.DATA
    inputs = root / "analyses/ccc_baselines_inputs"
    if cohort == "xenium":
        with np.load(inputs / "xenium_ccc_geometry.npz") as f:
            coords, types, qc = f["spatial"], f["labels"][f["codes"]], f["qc_mask"]
        with h5py.File(data / "xenium_rcc_genes.h5ad") as f:
            var = list(f["raw/var/_index"].asstr()[:])
            idx = np.array([var.index(g) for g in genes])
            counts = f["raw/X"][:, np.sort(idx)][:, np.argsort(idx)].astype("float32")
            totals = f["obs/transcript_counts"][:].astype("float32")
        scale = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
        return coords, types, np.log1p(np.maximum(counts, 0) * scale[:, None])[qc], np.zeros(len(coords))
    ad = anndata.read_h5ad(data / "cosmx_breast_compact.h5ad", backed="r")
    ann = pd.read_csv(inputs / "cosmx_ccc_cell_types.csv.gz", index_col="obs_index")
    types = ann.loc[ad.obs_names, "annotated_type"].to_numpy(str)
    values = ad[:, genes].X
    coords = ad.obs[["x","y"]].to_numpy("float64") * 0.120280519
    fov = ad.obs["fov"].to_numpy() if "fov" in ad.obs else ad.obs["fov_id"].to_numpy()
    ad.file.close()
    return coords, types, values.toarray() if sparse.issparse(values) else values, fov


def permute_groups(values, groups, rng):
    permuted = values.copy()
    for idx in groups:
        if len(idx) > 1:
            permuted[idx] = rng.permutation(permuted[idx])
    return permuted


def ranked(values):
    r = stats.rankdata(values)
    r -= r.mean()
    norm = np.linalg.norm(r)
    return r / norm if norm else np.full(len(r), np.nan)


def candidate_scores(root, cohort, labels):
    # For these 240 protein-grade axes RNA-support is structurally false, so the
    # archived positive-correlation multiplier (1 + RNA-support) is exactly one.
    if not labels.outcome_grade.eq("protein").all() or labels.rna_supported.any():
        raise ValueError("This benchmark requires the fixed protein-grade candidate panel")
    genes = sorted(set(labels.ligand) | set(labels.receptor))
    coords, types, expr, fov = load_cells(root, cohort, genes)
    tree = cKDTree(coords)
    type_names, type_codes = np.unique(types, return_inverse=True)
    results = []
    for receiver, family in labels.groupby("receiver_type"):
        idx = np.flatnonzero(types == receiver)
        if len(idx) > 1800:
            idx = np.sort(rng_for(cohort, receiver).choice(idx, 1800, replace=False))
        edges = cKDTree(coords[idx]).sparse_distance_matrix(tree, 75, output_type="coo_matrix")
        for inner in (0, 15):
            keep = ((edges.col != idx[edges.row]) &
                    (fov[edges.col] == fov[idx[edges.row]]))
            if inner:
                keep &= edges.data > inner
            adj = sparse.csr_matrix((np.ones(keep.sum()), (edges.row[keep], edges.col[keep])), shape=edges.shape)
            degree = np.asarray(adj.sum(axis=1)).ravel()
            eligible = degree >= 10
            adj = adj[eligible]
            ids = idx[eligible]
            comp = np.column_stack([adj @ (type_codes == c) for c in range(len(type_names))])
            comp = (comp / degree[eligible,None]).astype("float32")
            niches = MiniBatchKMeans(n_clusters=min(6,max(2,len(ids)//50)), n_init=10,
                                     random_state=0, batch_size=2048).fit_predict(comp)
            blocks = [np.clip(np.digitize(v,np.linspace(v.min(),float(v.max())+1e-6,11))-1,0,9)
                      for v in coords[ids].T]
            block = 10*blocks[1]+blocks[0]
            groups = [[np.flatnonzero(g==i) for i in np.unique(g)] for g in (niches,block)]
            receptors = sorted(set(labels.receptor))
            rec_rank = {g:ranked(expr[ids,genes.index(g)]) for g in receptors}
            for (sender,ligand), pairs in family.groupby(["sender_type","ligand"]):
                mask = types == sender
                exp = (adj @ (mask * expr[:,genes.index(ligand)])) / np.maximum(adj @ mask, 1)
                rank = ranked(exp)
                for row in pairs.itertuples():
                    r = rec_rank[row.receptor]
                    rho = rank @ r
                    # Disk is an independent reconstruction check; ring gets newly generated nulls.
                    result = dict(platform=cohort, candidate=row.candidate, inner_um=inner,
                                  outer_um=75, n_receivers=len(ids), observed_rho=rho,
                                  sender_fraction=float(np.mean((adj @ mask)/degree[eligible])))
                    if inner:
                        rng = rng_for(cohort,row.candidate)
                        decoys = [g for g in receptors if g != row.receptor]
                        exceed = np.zeros(4, int)
                        valid = np.zeros(4, int)
                        for _ in range(40):
                            null = np.array([permute_groups(rank, groups[0],rng) @ r,
                                             permute_groups(rank, groups[1],rng) @ r,
                                             rng.permutation(rank) @ r,
                                             rank @ rng.permutation(rec_rank[rng.choice(decoys)])])
                            valid += np.isfinite(null)
                            exceed += null >= rho - 1e-14
                        ps = np.where(valid > 0,(1+exceed)/(1+valid),np.nan)
                        gate = np.isfinite(rho) and rho > 0 and sum(ps < .05) >= 3
                        result.update(zip(["p_niche","p_block","p_expression","p_decoy"], ps))
                        result.update(null_passing=gate, score=max(rho,0) if gate else 0.)
                    results.append(result)
    return pd.DataFrame(results)


def bootstrap_difference(labels, scores, comparator):
    keys = ["sender_type","ligand","receiver_type","protein_outcome"]
    groups = list(labels.groupby(keys,sort=False).indices.values())
    y = labels.protein_supported.to_numpy(bool)
    rng = np.random.default_rng(487)
    deltas = []
    for _ in range(3000):
        ix = np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        if y[ix].min() == y[ix].max():
            continue
        def auc(v):
            pos = int(y[ix].sum())
            return (stats.rankdata(v[ix])[y[ix]].sum()-pos*(pos+1)/2)/(pos*(len(ix)-pos))
        deltas.append(auc(scores)-auc(comparator))
    low,high = np.quantile(deltas,[.025,.975])
    return dict(groups=len(groups), n_boot=len(deltas), seed=487,
                difference=roc_auc_score(y,scores)-roc_auc_score(y,comparator), low=low, high=high)
