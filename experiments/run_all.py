"""Run all four experiments end to end with the shared seed conventions.

Examples
--------
Smoke test (small synthetic, fast):
    python run_all.py --synthetic --seeds 3 --max-datasets 3 --max-n 1500

Full run (point ADBENCH_DIR at the ADBench .npz directory):
    ADBENCH_DIR=/path/to/adbench python run_all.py
"""
import argparse
from puread import config
from puread.datasets import get_datasets

import e1_synthetic
import e2_power_collapse
import e3_reversal
import e4_audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, default=len(config.SEEDS))
    ap.add_argument("--max-datasets", type=int, default=None)
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--skip", nargs="*", default=[], help="e.g. --skip e3 e4")
    args = ap.parse_args()

    seeds = config.SEEDS[:args.seeds]
    datasets = get_datasets(args.data_dir, args.synthetic,
                            args.max_datasets, args.max_n)
    print(f"[run_all] {len(datasets)} datasets, {len(seeds)} seeds, "
          f"rho grid {config.RHO_GRID}")

    if "e1" not in args.skip:
        e1_synthetic.run(seeds, config.RHO_GRID, config.E1_CLEAN_A,
                         config.E1_PI, config.E1_N, config.ALPHA)
    if "e2" not in args.skip:
        e2_power_collapse.run(datasets, seeds, config.RHO_GRID, config.ALPHA)
    if "e3" not in args.skip:
        e3_reversal.run(datasets, seeds, config.RHO_GRID, config.ALPHA,
                        config.REFERENCE_DETECTOR)
    if "e4" not in args.skip:
        e4_audit.run(datasets, seeds, 2.0, config.ALPHA,
                     config.REFERENCE_DETECTOR, m=300, n_boot=200)


if __name__ == "__main__":
    main()
