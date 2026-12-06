"""Resolve input and output roots for the paper checkout and standalone deposit."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANALYSES = Path(os.environ.get("ANALYSES_DIR", ROOT / "analyses"))
DATA = Path(os.environ.get("DATA_DIR") or os.environ.get("SPATIALCAUSAL_DATA") or ROOT / "data")
PRELIM = Path(os.environ.get("SPATIALCAUSAL_PRELIM_CODE") or next(
    (p / "shared/prelim_code" for p in ROOT.parents if (p / "shared/prelim_code").is_dir()),
    ROOT / "shared/prelim_code"))
