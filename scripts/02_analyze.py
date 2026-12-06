#!/usr/bin/env python3
"""Run all SpatialCausal v2.0 empirical, simulation, perturbation, and baseline pipelines."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from data_io import configure_runtime_env, resolve_dirs

STEPS = [
    ("p1", "run_p1_human_crossed_ablation.py"),
    ("p2", "run_p2_perturbmulti_repaired.py"),
    ("p3", "run_p3_simulation_benchmark.py"),
    ("p4", "run_p4_positive_intercellular_perturbation.py"),
    ("p5", "run_p5_multidonor_human_validation.py"),
    ("p6", "run_p6_ccc_baselines_comparison.py"),
    ("p7", "run_p7_ccrcc_690k_replication.py"),
    ("p8", "run_p8_audit_diagnostics.py"),
    ("nulls", "run_null_diagnostics.py"),
    ("p9", "run_p9_audit_cv_ridge_and_perturbmap.py"),
    ("guide-audit", "run_p2_perturbmulti_repaired.py"),
]


def main() -> int:
    configure_runtime_env()
    parser = argparse.ArgumentParser(description="Execute SpatialCausal benchmark and cohort pipelines.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--analyses-dir", type=Path, default=None)
    parser.add_argument("--steps", nargs="*", choices=[k for k, _ in STEPS], default=[k for k, _ in STEPS])
    args = parser.parse_args()

    data_dir, analyses_dir, _ = resolve_dirs(data_dir=args.data_dir, analyses_dir=args.analyses_dir)
    env = os.environ.copy()
    env["DATA_DIR"] = str(data_dir)
    env["ANALYSES_DIR"] = str(analyses_dir)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")

    scripts_dir = Path(__file__).resolve().parent
    for key, script_name in STEPS:
        if key not in args.steps:
            continue
        cmd = [sys.executable, str(scripts_dir / script_name)]
        if key == "guide-audit":
            cmd.append("--audit-only")
        print(f"\n>>> Running {script_name}")
        subprocess.run(cmd, env=env, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
