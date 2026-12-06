"""Label randomization with exposure eligibility and Hájek weights refitted for each draw."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def weighted_difference(treated, neutral, other, outcome, area, mouse):
    degree = treated + neutral
    keep = (degree >= 1) & (degree <= 3) & ((neutral == 0) | (treated == 0))
    degree, z = degree[keep], treated[keep] > 0
    stratum = np.unique(mouse[keep], return_inverse=True)[1] * 4 + degree
    def fractions(groups):
        total = np.bincount(groups)[groups]
        exposed = np.bincount(groups, weights=z)[groups]
        return exposed / total
    local = fractions(stratum)
    pooled = fractions(degree)
    valid = (pooled > 0) & (pooled < 1)
    prop = np.where((local > 0) & (local < 1), local, pooled)[valid].clip(.02, .98)
    X = np.column_stack([area[keep], other[keep], degree == 2, degree == 3])[valid]
    X = StandardScaler().fit_transform(X)
    y = outcome[keep][valid]
    resid = y - Ridge(alpha=10).fit(X, y).predict(X)
    return np.average(resid, weights=z[valid]/prop) - np.average(resid, weights=(~z[valid])/(1-prop))


def randomization_tests(lesions, adjacency, outcomes, neutral_pool, out_dir):
    genes = lesions.Gene.to_numpy()
    focal = np.isin(genes, ["Tgfbr2", "Socs1"])
    receivers = ~focal
    area = np.log1p(lesions["size.full"].to_numpy()[receivers].clip(1))
    mouse = lesions.mouse_id.to_numpy()[receivers]
    rows = []
    for radius, name in [(75, "intratumoral_TotalT_density"), (125, "intratumoral_CD4_density")]:
        edges = np.zeros((len(genes),len(genes)), dtype=bool)
        for (r, _), (idx, block) in adjacency.items():
            if r == radius:
                edges[np.ix_(idx, idx)] = block
        edges = sparse.csr_matrix(edges[receivers], dtype=int)
        y = np.log1p(outcomes[name][lesions.orig_idx.to_numpy()[receivers]].clip(0))
        y = (y - y.mean()) / y.std(ddof=1)
        total = np.asarray(edges.sum(axis=1)).ravel()
        for test, pool in [("Tgfbr2 vs seven controls", neutral_pool), ("Tgfbr2 vs F8", {"F8"}),
                           ("Tgfbr2 minus Socs1", neutral_pool)]:
            neutral = np.isin(genes, list(pool))
            swap = test == "Tgfbr2 minus Socs1"
            senders = focal if swap else (neutral | (genes == "Tgfbr2"))
            matrix = edges[:, senders]
            degree = np.asarray(matrix.sum(axis=1)).ravel()
            n_neutral = np.asarray(edges[:, neutral].sum(axis=1)).ravel()
            labels = (genes[senders] == "Tgfbr2").astype(int)
            lobes = lesions.lobe_id.to_numpy()[senders]
            groups = [np.flatnonzero(lobes == s) for s in np.unique(lobes)]
            def contrast(assignment):
                nt = matrix @ assignment
                if swap:
                    ns = degree - nt
                    return (weighted_difference(nt,n_neutral,total-nt-n_neutral,y,area,mouse)
                            - weighted_difference(ns,n_neutral,total-ns-n_neutral,y,area,mouse))
                return weighted_difference(nt,degree-nt,total-degree,y,area,mouse)
            observed = contrast(labels)
            hits = 0
            rng = np.random.default_rng(20261203)
            for _ in range(1999):
                perm = labels.copy()
                for idx in groups:
                    perm[idx] = rng.permutation(labels[idx])
                hits += abs(contrast(perm)) >= abs(observed)
            rows.append(dict(radius_um=radius, outcome=name, test=test, contrast=observed,
                             seed=20261203, permutations=1999, exceedances=hits, p=(hits+1)/2000))
    pd.DataFrame(rows).to_csv(out_dir / "perturbmap_spillover_label_randomization.csv", index=False)
