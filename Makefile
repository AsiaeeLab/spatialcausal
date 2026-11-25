PYTHON ?= python3
RSCRIPT ?= Rscript
DATA_DIR ?= ./data
ANALYSES_DIR ?= ./analyses
FIGURES_DIR ?= ./figures

.PHONY: install test download preprocess analyze figures report all clean-cache

install:
	$(PYTHON) -m pip install --no-deps -e ./package

test:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -m pytest package/tests -v

download:
	$(PYTHON) scripts/00_download_data.py --data-dir $(DATA_DIR) --verify-only

preprocess:
	$(PYTHON) scripts/01_preprocess.py --data-dir $(DATA_DIR) --analyses-dir $(ANALYSES_DIR)

analyze:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) scripts/02_analyze.py --data-dir $(DATA_DIR) --analyses-dir $(ANALYSES_DIR)

figures:
	$(PYTHON) scripts/03_make_figures_tables.py --analyses-dir $(ANALYSES_DIR) --figures-dir $(FIGURES_DIR)

report:
	for f in notebooks/0[0-5]_*.Rmd; do $(RSCRIPT) -e "rmarkdown::render('$$f')"; done

all: test figures report
