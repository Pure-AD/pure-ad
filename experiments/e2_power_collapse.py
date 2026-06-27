"""E2 -- power collapse on ADBench (score-independent noise).

Per dataset and seed we score every detector once on the clean data (cached),
then inject score-independent CCN over the rho-grid and recompute observed
AUROC. We report three estimands, mean +/- std over seeds, aggregated over
datasets:
  (i)   attenuation slope of (Atilde-1/2) on (A-1/2) across detectors (~ w);
  (ii)  Kendall tau between clean and noisy detector rankings (~ 1);
  (iii) fraction of detector pairs that become statistically unresolvable.
Also reports per-detector fit wall-clock time, mean +/- std.
"""
import os
import argparse
import numpy as np

from puread import config
from puread.datasets import get_datasets
from puread.detectors import DETECTOR_NAMES, score_detector
from puread.noise import inject_score_independent
from puread.metrics import auroc, purity_w, attenuation_slope, kendall
from puread.utils import mean_std, fmt, save_json


def _unresolvable_fraction(clean_by_seed, noisy_by_seed, z=1.96):
    """Fraction of detector pairs significant on clean labels but not noisy.

    clean_by_seed / noisy_by_seed: arrays [n_seed, n_det] of AUROC.
    Significance via |mean gap| > z * sem across seeds (paired by seed).
    """
    C = np.asarray(clean_by_seed, float)
    N = np.asarray(noisy_by_seed, float)
    nseed, ndet = C.shape
    if nseed < 2:
        return float("nan")
    sig_clean = sig_clean_unres = 0
    for i in range(ndet):
        for j in range(i + 1, ndet):
            gc = C[:, i] - C[:, j]
            gn = N[:, i] - N[:, j]
            if not (np.all(np.isfinite(gc)) and np.all(np.isfinite(gn))):
                continue
            sem_c = gc.std(ddof=1) / np.sqrt(nseed) + 1e-12
            sem_n = gn.std(ddof=1) / np.sqrt(nseed) + 1e-12
            res_c = abs(gc.mean()) > z * sem_c
            res_n = abs(gn.mean()) > z * sem_n
            if res_c:
                sig_clean += 1
                if not res_n:
                    sig_clean_unres += 1
    if sig_clean == 0:
        return float("nan")
    return sig_clean_unres / sig_clean


def run(datasets, seeds, rho_grid, alpha):
    print(f"\n=== E2: power collapse "
          f"({len(datasets)} datasets, {len(DETECTOR_NAMES)} detectors, "
          f"{len(seeds)} seeds) ===")
    # accumulators across datasets: per rho -> list of per-dataset seed-mean stats
    agg = {rho: {"slope": [], "tau": [], "unres": []} for rho in rho_grid}
    timing = {d: [] for d in DETECTOR_NAMES}

    for (name, X, y) in datasets:
        if np.unique(y).size < 2:
            continue
        # cache clean scores per (detector, seed)
        clean_scores = {d: {} for d in DETECTOR_NAMES}
        clean_A = np.full((len(seeds), len(DETECTOR_NAMES)), np.nan)
        for si, s in enumerate(seeds):
            for di, d in enumerate(DETECTOR_NAMES):
                sc, dt = score_detector(d, X, s)
                clean_scores[d][s] = sc
                clean_A[si, di] = auroc(sc, y)
                if dt == dt:
                    timing[d].append(dt)

        for rho in rho_grid:
            noisy_A = np.full((len(seeds), len(DETECTOR_NAMES)), np.nan)
            slopes, taus = [], []
            for si, s in enumerate(seeds):
                yt = inject_score_independent(y, rho, alpha, seed=s)
                for di, d in enumerate(DETECTOR_NAMES):
                    noisy_A[si, di] = auroc(clean_scores[d][s], yt)
                slopes.append(attenuation_slope(clean_A[si], noisy_A[si]))
                taus.append(kendall(clean_A[si], noisy_A[si]))
            agg[rho]["slope"].append(mean_std(slopes)[0])
            agg[rho]["tau"].append(mean_std(taus)[0])
            agg[rho]["unres"].append(_unresolvable_fraction(clean_A, noisy_A))
        print(f"  [{name}] n={X.shape[0]} done")

    # summarize
    summary = {}
    print("\n  rho |   slope (~w)    |  Kendall tau    | % unresolvable")
    for rho in rho_grid:
        w = 1.0 / (1.0 + rho)
        slope_s = fmt(agg[rho]["slope"])
        tau_s = fmt(agg[rho]["tau"])
        unres_s = fmt([100 * u for u in agg[rho]["unres"]], prec=1)
        summary[rho] = {"w_theory": w, "slope": slope_s,
                        "tau": tau_s, "pct_unresolvable": unres_s}
        print(f"  {rho:<4}| {slope_s:<15} | {tau_s:<15} | {unres_s}  (w={w:.2f})")

    timing_summary = {d: fmt(timing[d], prec=4) for d in DETECTOR_NAMES if timing[d]}
    save_json({"by_rho": summary, "fit_seconds": timing_summary},
              os.path.join(config.RESULTS_DIR, "e2_power_collapse.json"))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, default=len(config.SEEDS))
    ap.add_argument("--max-datasets", type=int, default=None)
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=config.ALPHA)
    args = ap.parse_args()
    datasets = get_datasets(args.data_dir, args.synthetic,
                            args.max_datasets, args.max_n)
    run(datasets, config.SEEDS[:args.seeds], config.RHO_GRID, args.alpha)


if __name__ == "__main__":
    main()
