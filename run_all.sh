#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
DATA_DIR="${DATA_DIR:-./data}"
ANALYSES_DIR="${ANALYSES_DIR:-./analyses}"
FIGURES_DIR="${FIGURES_DIR:-./figures}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1

python3 -m pytest package/tests -v
python3 scripts/00_download_data.py --data-dir "$DATA_DIR" --verify-only || true

if [[ "${RUN_FULL_RAW:-0}" == "1" ]]; then
  python3 scripts/01_preprocess.py --data-dir "$DATA_DIR" --analyses-dir "$ANALYSES_DIR"
  python3 scripts/02_analyze.py --data-dir "$DATA_DIR" --analyses-dir "$ANALYSES_DIR"
fi

python3 scripts/03_make_figures_tables.py --analyses-dir "$ANALYSES_DIR" --figures-dir "$FIGURES_DIR"
for f in notebooks/0[0-5]_*.Rmd; do
  Rscript -e "rmarkdown::render('$f')"
done
