# Shared report configuration for SpatialCausal eda-rmd v2 report suite.
# Render with rmarkdown::render(); knitr uses the document directory as its working directory.
Sys.setenv(
  OMP_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1"
)

REPORT_SUPPORT_DIR <- normalizePath(".", winslash = "/", mustWork = TRUE)

# Honor an existing reticulate environment, or a requested task interpreter.
# If neither is set, prefer /usr/bin/python3 when available so numpy/scipy/sklearn/h5py resolve cleanly.
if (!nzchar(Sys.getenv("RETICULATE_PYTHON", unset = ""))) {
  configured_python <- Sys.getenv("SPATIALCAUSAL_PYTHON", unset = "")
  if (nzchar(configured_python)) {
    Sys.setenv(RETICULATE_PYTHON = configured_python)
  } else if (file.exists("/usr/bin/python3")) {
    Sys.setenv(RETICULATE_PYTHON = "/usr/bin/python3")
  }
}

resolve_deposit_root <- function(required_dirs = c("analyses", "package")) {
  explicit_root <- Sys.getenv("SPATIALCAUSAL_DEPOSIT", unset = "")
  results_root  <- Sys.getenv("RESULTS_DIR", unset = "")
  legacy_root   <- Sys.getenv("DATA_CACHE", unset = "")
  candidates <- if (nzchar(explicit_root)) {
    explicit_root
  } else {
    unique(c(
      if (nzchar(results_root)) dirname(results_root) else character(0),
      if (nzchar(legacy_root)) legacy_root else character(0),
      "..",
      file.path("..", "code-deposit"),
      "code-deposit"
    ))
  }
  for (candidate in candidates) {
    if (all(dir.exists(file.path(candidate, required_dirs)))) {
      return(normalizePath(candidate, winslash = "/", mustWork = TRUE))
    }
  }
  stop(
    "Required study deposit was not found. Set SPATIALCAUSAL_DEPOSIT (or RESULTS_DIR) to the ",
    "directory containing ", paste(paste0(required_dirs, "/"), collapse = " and "),
    ".",
    call. = FALSE
  )
}

resolve_raw_data_root <- function(deposit_root) {
  explicit_data <- Sys.getenv("DATA_DIR", unset = "")
  if (!nzchar(explicit_data)) {
    explicit_data <- Sys.getenv("SPATIALCAUSAL_DATA", unset = "")
  }
  if (nzchar(explicit_data)) {
    if (!dir.exists(explicit_data)) {
      stop("DATA_DIR / SPATIALCAUSAL_DATA does not name an existing directory.", call. = FALSE)
    }
    return(normalizePath(explicit_data, winslash = "/", mustWork = TRUE))
  }
  # Missing raw multi-GB inputs are reported explicitly as unassessed rather than passing QC.
  file.path(deposit_root, "data")
}

resolve_derived_dir <- function(deposit_root) {
  explicit_res <- Sys.getenv("RESULTS_DIR", unset = "")
  derived_dir <- if (nzchar(explicit_res)) {
    file.path(explicit_res, "derived")
  } else {
    file.path(deposit_root, "results", "derived")
  }
  if (!dir.exists(derived_dir)) {
    dir.create(derived_dir, recursive = TRUE, showWarnings = FALSE)
  }
  normalizePath(derived_dir, winslash = "/", mustWork = TRUE)
}
