"""Extract the fixed geometry and cell annotations used by the simulation and CCC benchmark."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def prepare(source, destination):
    sim = destination / "p3_simulation_benchmark"
    ccc = destination / "ccc_baselines_inputs"
    sim.mkdir(parents=True, exist_ok=True)
    ccc.mkdir(parents=True, exist_ok=True)
    area = pd.read_csv(source / "p1_cell_annotations.csv.gz", usecols=["cell_area"]).cell_area.to_numpy("float32")
    with np.load(source / "p1_analysis_arrays.npz") as data:
        xy = data["spatial"].astype("float32")
        types = data["cell_types"].astype(str)
        labels, codes = np.unique(types, return_inverse=True)
        np.savez_compressed(ccc / "xenium_ccc_geometry.npz", spatial=xy, qc_mask=data["qc_mask"],
                            labels=labels, codes=codes.astype("uint8"))
    window = (xy[:,0] >= 2000) & (xy[:,0] <= 5800) & (xy[:,1] >= 1500) & (xy[:,1] <= 5300)
    labels, codes = np.unique(types[window], return_inverse=True)
    np.savez_compressed(sim / "rcc_coordinate_window.npz", xy=xy[window], labels=labels,
                        codes=codes.astype("uint8"), area=area[window])
    annotations = pd.read_csv(source / "p20_cosmx_cell_annotations_v7.csv.gz", usecols=["obs_index","annotated_type"])
    annotations.to_csv(ccc / "cosmx_ccc_cell_types.csv.gz", index=False, compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Phase 1 results directory")
    parser.add_argument("destination", type=Path, help="Analyses directory")
    args = parser.parse_args()
    prepare(args.source, args.destination)
