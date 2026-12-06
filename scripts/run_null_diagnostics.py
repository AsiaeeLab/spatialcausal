"""Paired W2 and W4 zero-signaling stress tests on the original RCC geometry."""
import numpy as np
import pandas as pd
from scipy import sparse, stats
import run_p3_simulation_benchmark as sim


def archive_calibration():
    directory = sim.OUT_DIR
    df = pd.read_csv(directory / "simulation_8worlds_replicates.csv")
    w2 = df[(df.world == "W2_Sharp_Null_Homophily") &
            (df.method == "SpatialCausal_Buffered_CVRidge")]
    calls = int(((w2.ci_low > 0) | (w2.ci_high < 0)).sum())
    test = stats.binomtest(calls, len(w2), 0.05)
    ci = test.proportion_ci()
    pd.DataFrame([dict(n=len(w2), calls=calls, fpr=calls/len(w2), ci_low=ci.low,
                       ci_high=ci.high, p_exact=test.pvalue, mean_se=w2.se.mean(),
                       empirical_sd=w2.est.std())]).to_csv(directory / "w2_exact_calibration.csv", index=False)

    factorial = pd.read_csv(directory / "factorial_calibration_benchmark.csv")
    lookup = factorial[factorial.world==w2.world.iloc[0]].set_index(
        ["split_strategy","nuisance_model","variance_estimator","block_size_um"])
    rows = []
    for split, learner, variance in [
        ("Random_Cell_KFold","Raw_Tree_HGBT","cell_iid"),
        ("Random_Cell_KFold","Raw_Tree_HGBT","shifted_blocks"),
        ("Random_Cell_KFold","CV_Stacked_Linear_HGBT","shifted_blocks"),
        ("Buffered_Interleaved_2D","CV_Stacked_Linear_HGBT","shifted_blocks")]:
        item = lookup.loc[(split,learner,variance,550.)]
        n = int(item.n_reps)
        rows.append(dict(split=split,learner=learner,variance=variance,n=n,
                         calls=round(n*item.positive_or_false_call_rate),fpr=item.positive_or_false_call_rate))
    pd.DataFrame(rows).to_csv(directory / "w2_factorial_attribution.csv",index=False)


def audit_buffer_geometry(geo):
    """Check sender reuse and the closest held-out receiver for each buffered fold."""
    from scipy.spatial import cKDTree
    edges, xy = geo["M_disk"], geo["xy_el"]
    rows = []
    for fold in geo["plan_2d_550"].folds:
        train, test = fold.train_idx, fold.test_idx
        shared = np.intersect1d(edges[train].indices, edges[test].indices)
        distance = cKDTree(xy[train]).query(xy[test], k=1)[0].min()
        rows.append(dict(fold=fold.fold_id, train=len(train), test=len(test),
                         shared_senders=len(shared), min_receiver_distance_um=distance))
    pd.DataFrame(rows).to_csv(sim.OUT_DIR / "buffered_fold_geometry.csv",index=False)


def paired_nulls(n_reps=100):
    geo = sim.build_geometry_fixture()
    audit_buffer_geometry(geo)
    ring, contact = geo["M_ring"], geo["M_cont"]
    xy, receivers = geo["xy_all"], geo["xy_el"]
    receiver_idx = geo["rec_idx"][geo["elig_idx"]]
    links = ring.tocoo()
    distance = np.linalg.norm(receivers[links.row] - xy[links.col], axis=1)
    # The audit implementation used 25 µm; its report specified 30 µm. Evaluate both.
    tails = {}
    for upper in (25,30):
        mask = distance <= upper
        matrix = sparse.csr_matrix((np.ones(mask.sum()), (links.row[mask],links.col[mask])), shape=ring.shape)
        tails[upper] = matrix.multiply(1 / np.maximum(np.asarray(matrix.sum(axis=1)), 1)).tocsr()
    pi = geo["ring_comp_el"][:, geo["s_col"]]
    pi = (pi - pi.mean()) / pi.std(ddof=1)
    area, nc = geo["log_area_el"], geo["n_cont_snd_el"]
    rows = []
    for rep in range(n_reps):
        rng = np.random.default_rng(800000 + rep)
        shared = sim.sample_spatial_gp_rff(xy, 150, rng)
        short = sim.sample_spatial_gp_rff(xy, 60, rng)
        independent = sim.sample_spatial_gp_rff(receivers, 90, rng)
        eps = rng.normal(0, 0.85, len(receivers))
        z4 = 0.45 * shared + rng.normal(0, 0.9, len(xy))
        z2 = 0.65 * short + 0.50 * shared + rng.normal(0, 0.7, len(xy))
        baseline2 = 0.45 * pi + 0.30 * area + 0.5 * eps
        baseline4 = 0.45 * (nc > 0) * (contact @ z4) + 0.25 * nc * 0.15 + 0.20 * pi + eps
        for label, marks, y in [
            ("W2 independent", z2, baseline2 + 0.65 * independent),
            ("W2 shared 150 um", z2, baseline2 + 0.65 * shared[receiver_idx]),
            ("W4 contact only", z4, baseline4),
            *((f"W4 {fraction}% tail 15-{upper} um", z4,
               baseline4 + .45*fraction/100 * (matrix @ z4))
              for upper,matrix in tails.items() for fraction in (10,20)),
        ]:
            exposure = ring @ marks
            h = np.column_stack([area, geo["ring_comp_el"], geo["n_ring_snd_el"], nc, contact @ marks])
            residuals = sim._crossfit_with_plan(exposure, y, h, geo["plan_2d_550"], "cv_ridge", rep)
            result = sim._eval_from_residuals(exposure, y, *residuals, receivers, geo["sid_el"], geo["cids_550"], 550)
            rows.append(dict(null=label, rep=rep, seed=800000 + rep, estimate=result["est"],
                             se=result["se"], low=result["ci_low"], high=result["ci_high"],
                             false_call=result["ci_low"] > 0 or result["ci_high"] < 0))
    data = pd.DataFrame(rows)
    data.to_csv(sim.OUT_DIR / "paired_null_replicates.csv", index=False)
    data.groupby("null").agg(n=("rep","size"), calls=("false_call","sum"), mean_slope=("estimate","mean"),
                             empirical_sd=("estimate","std"), mean_se=("se","mean")).to_csv(sim.OUT_DIR / "paired_null_summary.csv")


if __name__ == "__main__":
    archive_calibration()
    paired_nulls()
