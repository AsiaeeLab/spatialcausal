# SpatialCausal v2.1 — Self-Contained Code, Derived Archive & Reproducibility Deposit

**Paper:** *Disentangling the causal roles of cell state and abundance in spatial omics*  
**Authors:** Amir Asiaee<sup>1,*</sup>, Siyuan Ma<sup>1</sup>, and Hirak Sarkar<sup>2</sup>  
<sup>1</sup>Department of Biostatistics, Vanderbilt University Medical Center, Nashville, TN, USA (`amir.asiaeetaheri@vumc.org`)  
<sup>2</sup>Department of Computer Science, College of Connected Computing, Vanderbilt University, Nashville, TN, USA  
**License:** MIT (`LICENSE`)

---

## Scientific Overview

Spatial omics assays measure both the lineage composition of neighboring cells and their molecular state, yet product or unadjusted exposures mix cell replacement with state variation. **SpatialCausal v2.1** estimates composition-adjusted sender-state slopes alongside reference-explicit cell-replacement slopes via:

1. **Concentric ring decomposition (`estimands.py`):** Partitions each receiver's neighborhood into a $0\text{--}15\,\mu\text{m}$ inner proximity zone and a $15\text{--}75\,\mu\text{m}$ outer ring governed by the closed composition simplex $\Delta^{K-1}$ ($\sum_{k=1}^K \pi_{i,k} = 1$), with sensitivity checks across a prespecified $(10, 15, 20\,\mu\text{m}) \times (50, 75, 100\,\mu\text{m})$ radius grid and full $75\,\mu\text{m}$ outer-ring boundary guards.

2. **Balanced 2D buffered cross-fitting & shifted macro-block inference (`spatial_cv.py`, `estimands.py`):** Splits multi-specimen cohorts strictly by biological specimen and partitions single-specimen maps into spatially balanced two-dimensional interleaved blocks (`interleaved_2d`), purging all training observations within $2 r_{\mathrm{out}} + r_{\mathrm{buf}}$ ($170\text{--}200\,\mu\text{m}$) of held-out blocks, pairing CV-stacked `RidgeCV + HistGradientBoostingRegressor` nuisances with half-shifted macro-block variance estimation and matched `RidgeCV`/`OLS` baselines.

3. **Perturbation surrogate eligibility & animal-level spillover (`perturbation.py`):** Enforces a three-split run-residualized surrogate gate ($\text{AUROC}_g \ge 0.58$, $t_g \ge 3.0$) with explicit size-eligibility and abstention denominators plus first-stage $\mathrm{SE}(\hat{\Delta}_g)$ delta-method propagation, and estimates degree-by-block standardized Hájek neighbor contrasts with mouse-level replication accounting.

---

## Public Datasets & Accessions (9 Cohorts, >3.9M Units)

| Cohort Name | Modality & Scale | Public Provenance / Accession |
|---|---|---|
| **Xenium Human RCC #1 (Discovery)** | 10x Xenium FFPE 405-gene RNA + 27-plex protein (465,534 XOA raw; 453,618 QC cells; 58,718 tumor receivers) | 10x Genomics Xenium Human Kidney Cancer FFPE (`https://www.10xgenomics.com/datasets`) |
| **Xenium Human ccRCC #2 (External Replication)** | 10x Xenium V1 FFPE 477-gene RNA + 27-plex protein (690,322 XOA raw; 630,355 QC cells; 35,187 neoplastic ccRCC receivers) | 10x Genomics `xenium-protein-ffpe-human-renal-ccrcc` (`AcePix Biosciences`, UUID `40682085-6a87-4bff-9240-712c1e3ecd16`) |
| **CosMx Human Breast Carcinoma** | Bruker CosMx WTA + 68-plex protein (83,564 cells; 17,006 FOV-interior tumor receivers) | Bruker Spatial Biology CosMx FFPE Human Breast Multiomic |
| **Schürch 35-Patient Human CRC CODEX** | 56-marker CODEX across 140 TMA cores (258,385 raw; 251,028 QC cells; 22,824 receivers; 35 donors) | Mendeley Data `doi:10.17632/mpjzbtfgfr.1` |
| **Saunders PerturbMulti Mouse Liver** | 209-gene MERFISH (2,206,191 cells) + 18-plex protein (99,294 cells; 79,048 concordant singlets) | HuggingFace `xingjiepan/PerturbMulti` |
| **Dhainaut Perturb-map KP Lung (MICSSS)** | Multiplexed clonal imaging (2,192 lesions across 8 mice and 41 lobes) | EMBL-EBI BioStudies `S-BIAD267` |
| **Dhainaut Perturb-map KP Lung (Visium)** | 10x Visium (7,627 in-tissue spots across 4 sections from 3 official mice) | NCBI GEO `GSE193460` (`GSM5808054`–`GSM5808057`) |
| **Shen Brain Stereo-seq & Baysoy Perturb-DBiT** | Stereo-seq CRISPR (229,775 cellbins, 3 chips) & Spatial DBiT (32,079 px, 14 tables) | NCBI GEO `GSE274447` & `GSE319277` |

---

## Standalone Verification & Reproduction (Zero External Paths Required)

All derived CSV and JSON tables are bundled under `analyses/`, and the complete `spatialcausal` Python package and unit test suite are bundled under `package/`.

1. **Run unit and regression tests (`5/5` tests):**
   ```bash
   PYTHONPATH=./package python3 -m pytest package/tests -v
   ```

2. **Regenerate all 6 main figures (`fig1`–`fig6`), 3 Extended Data figures (`ed_fig1`–`ed_fig3`), and `summary_tables_index.csv` (including `>= 6.5 pt` `\textwidth` font-floor verification):**
   ```bash
   python3 scripts/03_make_figures_tables.py --analyses-dir ./analyses --figures-dir ./figures
   ```

3. **Programmatically verify manuscript and supplement numbers against `analyses/`:**
   ```bash
   python3 scripts/verify_manuscript_numbers.py --analyses-dir ./analyses
   ```

4. **Render all six self-contained R Markdown reports (`00_index.html` .. `05_human_carcinoma_cohorts.html`):**
   ```bash
   for f in notebooks/0[0-5]_*.Rmd; do Rscript -e "rmarkdown::render('$f')"; done
   ```

5. **Optional full raw-archive recomputation (`p1`–`p8`, when raw multi-GB datasets are downloaded to `./data`):**
   ```bash
   python3 scripts/00_download_data.py --data-dir ./data
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python3 scripts/02_analyze.py --data-dir ./data --analyses-dir ./analyses
   ```
