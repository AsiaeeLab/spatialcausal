"""Reporting helpers for balanced batch demo labels and explicit gate-threshold denominators."""
import numpy as np
import pandas as pd


def balanced_binary_labels(batch, positives_per_batch, rng):
    """Randomize the exact same positive count within each equal-sized demo batch."""
    batch = np.asarray(batch)
    labels = np.zeros(len(batch), dtype=int)
    for name in np.unique(batch):
        indices = np.flatnonzero(batch == name)
        if not 0 <= positives_per_batch <= len(indices):
            raise ValueError("Positive count must fit within every batch.")
        labels[rng.choice(indices, positives_per_batch, replace=False)] = 1
    return labels


def _boolean(series, name):
    if series.isna().any() or not series.isin([True, False, 0, 1]).all():
        raise ValueError(f"{name} must contain complete Boolean values.")
    return series.astype(bool)


def gate_threshold_summary(gate, calibration,
                           thresholds=(0.50, 0.55, 0.58, 0.60, 0.62),
                           strong_z=3.5, call_z=2.58, shift_t=3.0):
    """Report false-call rates with explicit denominators and abstention."""
    gate_columns = {"identifier", "evaluable_at_gate", "within_batch_gate_auc", "oos_shift_tstat"}
    cal_columns = {"identifier", "kind", "theta_z", "theta_crispr_eval", "tau_shift_scaled", "tau_z"}
    for name, frame, required in (("gate", gate, gate_columns), ("calibration", calibration, cal_columns)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"Missing {name} columns: {missing}")
    if gate["identifier"].isna().any() or gate["identifier"].duplicated().any():
        raise ValueError("Gate identifiers must be complete and unique.")
    eligible = _boolean(gate["evaluable_at_gate"], "evaluable_at_gate")
    strong = calibration.loc[(calibration["kind"] == "target_gene") & (calibration["theta_z"].abs() >= strong_z)]
    controls = calibration.loc[calibration["kind"] == "control_guide"]
    finite_arrays = [
        strong[["theta_crispr_eval", "tau_shift_scaled"]].to_numpy(),
        controls[["tau_z"]].to_numpy(),
        gate.loc[eligible, ["within_batch_gate_auc", "oos_shift_tstat"]].to_numpy(),
    ]
    if any(not np.isfinite(values).all() for values in finite_arrays):
        raise ValueError("Required evaluation/gating values contain missing or non-finite entries.")
    rows = []
    for threshold in thresholds:
        ungated = threshold <= 0.50
        if ungated:
            selected, selected_controls = strong, controls
        else:
            passed = set(gate.loc[eligible & (gate["within_batch_gate_auc"] >= threshold) &
                                  (gate["oos_shift_tstat"] >= shift_t), "identifier"])
            selected = strong.loc[strong["identifier"].isin(passed)]
            selected_controls = controls.loc[controls["identifier"].isin(passed)]
        n_controls, n_passed = len(controls), len(selected_controls)
        n_false = int((selected_controls["tau_z"].abs() > call_z).sum())
        match = ((np.sign(selected["theta_crispr_eval"]) == np.sign(selected["tau_shift_scaled"])).mean()
                 if len(selected) else np.nan)
        rmse = (float(np.sqrt(np.mean((selected["tau_shift_scaled"] - selected["theta_crispr_eval"]) ** 2)))
                if len(selected) else np.nan)
        rmse_zero = (float(np.sqrt(np.mean(selected["theta_crispr_eval"] ** 2))) if len(selected) else np.nan)
        rows.append({
            "Gate_Mode": "ungated" if ungated else "gated",
            "AUROC_Floor": threshold,
            "N_Strong_Total": len(strong),
            "N_Strong_Evaluated": len(selected),
            "Strong_Retention_Pct": 100 * len(selected) / len(strong) if len(strong) else np.nan,
            "Sign_Concordance_Pct": 100 * match,
            "RMSE_Tau": rmse,
            "RMSE_Zero": rmse_zero,
            "N_Control_Contrasts_All": n_controls,
            "N_Control_Contrasts_Passed": n_passed,
            "N_Control_False_Calls": n_false,
            "Control_Retention_Pct": 100 * n_passed / n_controls if n_controls else np.nan,
            "NTC_False_Calls_All_Pct": 100 * n_false / n_controls if n_controls else np.nan,
            "NTC_False_Calls_Passed_Pct": 100 * n_false / n_passed if n_passed else np.nan,
        })
    result = pd.DataFrame(rows)
    for column in result.columns:
        if column.endswith("_Pct"):
            result[column] = result[column].round(1)
    result[["RMSE_Tau", "RMSE_Zero"]] = result[["RMSE_Tau", "RMSE_Zero"]].round(4)
    return result
