"""Gene-level uncertainty and comparator-disjoint prediction on the M6 evaluation runs."""
from itertools import product
import numpy as np
import pandas as pd
from scipy import stats
from spatialcausal import fit_sender_state_shift


def evaluate(out_dir, candidates, obs, X, Y, proteins, eval_idx, baseline, xy, runs):
    original = pd.read_csv(out_dir / "cohort_M6_guide_shift_calibration.csv")
    gate = obs[(obs.split_role=="gate") & (obs.cell_type=="Hep")]
    rows, run_rows = [], []
    for kind, gene, features, fit, treated, controls in candidates:
        if kind != "target_gene" or not fit.passed_gate:
            continue
        for run, d in gate.groupby("dataset", observed=True):
            run_rows.append(dict(gene=gene, run=run, n_gate_hepatocytes=len(d),
                                 target=(d.gene_or_blank==gene).sum(), controls=(d.barcode_kind=="control").sum()))
        # Start from the identical fixed evaluation sample; remove this gene and every comparator control.
        keep = ~(treated | controls)[eval_idx]
        ix = eval_idx[keep]
        exposure = X[ix][:,features] @ fit.weights + fit.intercept
        for row in original[original.identifier==gene].itertuples():
            sh = fit_sender_state_shift(exposure, Y[ix, proteins.index(row.protein)], baseline[keep],
                                       xy[keep], runs[keep], 25., delta_shift=fit.oos_shift_delta,
                                       nuisance_method="cv_ridge", n_splits=3)
            rows.append(dict(gene=gene, protein=row.protein, n_observational=len(ix),
                             predicted=sh.effect, experimental=row.theta_crispr_eval))
    data = pd.DataFrame(rows)
    data.to_csv(out_dir / "perturbmulti_disjoint_predictions.csv",index=False)
    pd.DataFrame(run_rows).to_csv(out_dir / "perturbmulti_gate_by_run.csv",index=False)
    ctrl = original[original.kind=="control_guide"]
    ci = stats.binomtest(0,ctrl.identifier.nunique()).proportion_ci()
    summary = []
    for label,d in [("published",original[(original.kind=="target_gene") & original.passed_gate].rename(
            columns={"identifier":"gene", "tau_shift_scaled":"predicted","theta_crispr_eval":"experimental"})),
                    ("comparator_disjoint",data)]:
        correct = d.predicted*d.experimental > 0
        loss = (d.predicted-d.experimental)**2
        improvements = (d.experimental**2-loss).groupby(d.gene).sum()
        signs = correct.groupby(d.gene).mean()-.5
        flips = np.array(list(product([-1,1],repeat=len(signs))))
        def flip_p(v):
            return np.mean(abs(flips@v) >= abs(v.sum())-1e-12)
        summary.append(dict(specification=label, genes=len(signs), n=len(d), correct=correct.sum(),
                            rmse=np.sqrt(loss.mean()), zero_rmse=np.sqrt(np.mean(d.experimental**2)),
                            p_sign=flip_p(signs), p_mse=flip_p(improvements)))
    pd.DataFrame(summary).to_csv(out_dir / "perturbmulti_gene_flip_uncertainty.csv",index=False)
    rows = []
    for kind,col in [("conditional","tau_z"),("delta","tau_z_delta_propagated")]:
        for rule,crit in [("normal_2.58",2.58),("t_2",stats.t.ppf(.995,2))]:
            rows.append(dict(se=kind, reference=rule, critical=crit, n=len(ctrl),
                             calls=(ctrl[col].abs()>crit).sum(), ntc_guides=ctrl.identifier.nunique(),
                             zero_pass_upper_95=ci.high))
    pd.DataFrame(rows).to_csv(out_dir / "perturbmulti_control_thresholds.csv",index=False)
