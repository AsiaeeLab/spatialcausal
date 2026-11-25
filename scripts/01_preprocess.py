#!/usr/bin/env python3
"""Preprocess raw Xenium RCC RNA+protein data and verify cohort schemas."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from data_io import (
    configure_runtime_env,
    load_cosmx,
    preprocess_xenium_rcc,
    read_obs_frame,
    resolve_dirs,
)


def main() -> int:
    configure_runtime_env()
    parser = argparse.ArgumentParser(description="Preprocess raw cohorts into analysis-ready caches.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--analyses-dir", type=Path, default=None)
    args = parser.parse_args()

    data_dir, analyses_dir, _ = resolve_dirs(data_dir=args.data_dir, analyses_dir=args.analyses_dir)
    out_dir = preprocess_xenium_rcc(data_dir, analyses_dir)
    gene_obs = read_obs_frame(data_dir / "xenium_rcc_genes.h5ad")
    cosmx = load_cosmx(data_dir)
    print(f"Preprocessed Xenium RCC ({len(gene_obs):,} raw cells) -> {out_dir}")
    print(f"Verified CosMx Breast ({len(cosmx.obs):,} cells, {len(cosmx.protein_names)} protein channels)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
