"""Replay a selected replicate in every archived world against its deposited methods."""
import argparse
import numpy as np
import pandas as pd
import run_p3_simulation_benchmark as sim


def verify(rep, w2_primary):
    sim._init_worker(sim.build_geometry_fixture())
    archive = pd.read_csv(sim.OUT_DIR / "simulation_8worlds_replicates.csv")
    cols = ["est", "se", "ci_low", "ci_high", "exposure_sd", "outcome_sd"]
    if w2_primary:
        world = "W2_Sharp_Null_Homophily"
        expected = archive[(archive.world == world) & (archive.method == "SpatialCausal_Buffered_CVRidge")].set_index("rep").sort_index()
        regenerated = [sim.run_one_replicate((world, i), primary_only=True)[0][0] for i in expected.index]
        actual = pd.DataFrame(regenerated).set_index("rep")
        np.testing.assert_allclose(expected[cols], actual[cols], atol=1e-9, rtol=1e-8)
        print(f"{len(actual)} W2 ridge fits replayed, {actual.sig_call.sum()} false calls")
        return
    for world in sim.WORLD_SEED_OFFSETS:
        rows, _, _ = sim.run_one_replicate((world, rep))
        expected = archive[(archive.world == world) & (archive.rep == rep)].set_index("method").sort_index()
        actual = pd.DataFrame(rows).set_index("method").sort_index()
        pd.testing.assert_index_equal(expected.index, actual.index)
        np.testing.assert_allclose(expected[cols], actual[cols], atol=1e-9, rtol=1e-8, equal_nan=True)
        print(world, sim.simulation_seed(world, rep), len(rows), "method rows replayed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rep", type=int, choices=range(250), default=0, metavar="0..249")
    parser.add_argument("--w2-primary", action="store_true", help="Replay every published W2 buffered ridge fit")
    args = parser.parse_args()
    verify(args.rep, args.w2_primary)
