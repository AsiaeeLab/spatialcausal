#!/usr/bin/env python3
"""Generate all main (Fig. 1-6) and Extended Data (ED Fig. 1-3) vector PDFs, PNGs, and table index."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from data_io import configure_runtime_env, resolve_dirs


def build_table_index(analyses_dir: Path) -> Path:
    rows = []
    for p in sorted(analyses_dir.glob("*/*.csv")):
        if p.parent.name in ("preprocessed", "ccc_baselines_inputs"):
            continue
        df = pd.read_csv(p, nrows=5)
        with p.open("r", encoding="utf-8") as fh:
            n_rows = max(0, sum(1 for _ in fh) - 1)
        rows.append(
            {
                "analysis_group": p.parent.name,
                "table_file": p.name,
                "rows": n_rows,
                "columns": df.shape[1],
                "column_names": "; ".join(df.columns.tolist()),
            }
        )
    out_csv = analyses_dir / "summary_tables_index.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    tables_dir = analyses_dir.parent / "tables"
    if tables_dir.is_dir():
        pd.DataFrame(rows).to_csv(tables_dir / "summary_tables_index.csv", index=False)
    return out_csv


def main() -> int:
    configure_runtime_env()
    parser = argparse.ArgumentParser(description="Build publication figures and summary table index.")
    parser.add_argument("--analyses-dir", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    args = parser.parse_args()

    _, analyses_dir, figures_dir = resolve_dirs(analyses_dir=args.analyses_dir, figures_dir=args.figures_dir)
    env = os.environ.copy()
    env["ANALYSES_DIR"] = str(analyses_dir)
    env["FIGURES_DIR"] = str(figures_dir)

    scripts_dir = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(scripts_dir / "make_nmeth_figures.py")], env=env, check=True)
    idx_path = build_table_index(analyses_dir)
    print(f"Wrote figure PDFs/PNGs to {figures_dir} and table index to {idx_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
