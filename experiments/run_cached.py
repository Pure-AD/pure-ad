"""Combined runner for E2/E3/E4 that scores each detector's CLEAN output once
per (dataset, seed) and reuses the cache for all three experiments.

This avoids refitting detectors three times. E1 is separate (synthetic 1-D).
Reports mean +/- std over the shared seeds; numbers map onto Tables 2-5.
"""
import os
import argparse
import numpy as np

from puread import config
from puread.datasets import get_datasets
from puread.detectors import DETECTOR_NAMES, score_detector
from puread.noise import inject_score_independent, inject_score_dependent
from puread.metrics import (auroc, purity_w, attenuation_slope, kendall,
                     decomposition_bc, predict_gap, correct_auroc)
from puread.utils import mean_std, fmt, save_json
from e2_power_collapse import _unresolvable_fraction
from e3_reversal import _pair_stats


def build_cache(datasets, seeds):
    """cache[ds][seed] = (y, {det: scores}); clean_A[ds] = [nseed, ndet]."""
    cache, cleanA = {}, {}
    timing = {d: [] for d in DETECTOR_NAMES}
    for (name, X, y) in datasets:
        if np.unique(y).size < 2:
            continue
        cache[name] = {"y": y, "scores": {s: {} for s in seeds}}
        A = np.full((len(seeds), len(DETECTOR_NAMES)), np.nan)
        for si, s in enumerate(seeds):
            for di, d in enumerate(DETECTOR_NAMES):
                sc, dt = score_detector(d, X, s)
                cache[name]["scores"][s][d] = sc
                A[si, di] = auroc(sc, y)
                if dt == dt:
                    timing[d].append(dt)
        cleanA[name] = A
        print(f"  [cache] {name} n={X.shape[0]} scored")
    return cache, cleanA, timing


def e2(cache, cleanA, seeds, rho_grid, alpha):
    print("\n=== E2: power collapse (score-independent) ===")
    agg = {r: {"slope": [], "tau": [], "unres": []} for r in rho_grid}
    for name in cache:
        y = cache[name]["y"]
        C = cleanA[name]
        for rho in rho_grid:
            N = np.full_like(C, np.nan)
            slopes, taus = [], []
            for si, s in enumerate(seeds):
                yt = inject_score_independent(y, rho, alpha, seed=s)
                for di, d in enumerate(DETECTOR_NAMES):
                    N[si, di] = auroc(cache[name]["scores"][s][d], yt)
                slopes.append(attenuation_slope(C[si], N[si]))
                taus.append(kendall(C[si], N[si]))
            agg[rho]["slope"].append(mean_std(slopes)[0])
            agg[rho]["tau"].append(mean_std(taus)[0])
            agg[rho]["unres"].append(_unresolvable_fraction(C, N))
    out = {}
    print("  rho |  slope (~w)     | Kendall tau     | % unresolvable")
    for rho in rho_grid:
        w = 1 / (1 + rho)
        row = {"w": round(w, 3), "slope": fmt(agg[rho]["slope"]),
               "tau": fmt(agg[rho]["tau"]),
               "unres": fmt([100 * u for u in agg[rho]["unres"]], 1)}
        out[rho] = row
        print(f"  {rho:<4}| {row['slope']:<15} | {row['tau']:<15} | "
              f"{row['unres']}  (w={w:.2f})")
    return out


def e3(cache, cleanA, seeds, rho_grid, alpha, ref):
    print(f"\n=== E3: rank reversal (score-dependent, ref={ref}) ===")
    agg = {r: {"rev": [], "tau": [], "agree": []} for r in rho_grid}
    for name in cache:
        y = cache[name]["y"]
        C = cleanA[name]
        for rho in rho_grid:
            revs, taus, agrees = [], [], []
            for si, s in enumerate(seeds):
                sc_map = cache[name]["scores"][s]
                ref_sc = sc_map.get(ref)
                if ref_sc is None or not np.all(np.isfinite(ref_sc)):
                    ref_sc = sc_map[DETECTOR_NAMES[0]]
                yt = inject_score_dependent(y, ref_sc, rho, alpha, seed=s)
                N = np.array([auroc(sc_map[d], yt) for d in DETECTOR_NAMES])
                w = purity_w(y, yt)
                bc = [decomposition_bc(sc_map[d], y, yt) for d in DETECTOR_NAMES]
                n_rev, _, n_ok = _pair_stats(C[si], N, w, bc)
                revs.append(n_rev)
                taus.append(kendall(C[si], N))
                agrees.append(100 * n_ok / n_rev if n_rev > 0 else np.nan)
            agg[rho]["rev"].append(mean_std(revs)[0])
            agg[rho]["tau"].append(mean_std(taus)[0])
            agg[rho]["agree"].append(mean_std(agrees)[0])
    out = {}
    print("  rho | #reversals   | Kendall tau    | pred/obs agree %")
    for rho in rho_grid:
        row = {"rev": fmt(agg[rho]["rev"], 2), "tau": fmt(agg[rho]["tau"]),
               "agree": fmt(agg[rho]["agree"], 1)}
        out[rho] = row
        print(f"  {rho:<4}| {row['rev']:<13}| {row['tau']:<15}| {row['agree']}")
    return out


def e4(cache, seeds, rho, alpha, ref):
    print(f"\n=== E4: audit & correction (rho={rho}) ===")
    name = next(iter(cache))
    y = cache[name]["y"]
    w_hats, rho_hats, beta_hats = [], [], []
    per = {d: {"raw": [], "c": [], "corr": []} for d in DETECTOR_NAMES}
    for s in seeds:
        sc_map = cache[name]["scores"][s]
        ref_sc = sc_map.get(ref)
        if ref_sc is None or not np.all(np.isfinite(ref_sc)):
            ref_sc = sc_map[DETECTOR_NAMES[0]]
        yt = inject_score_dependent(y, ref_sc, rho, alpha, seed=s)
        rng = np.random.default_rng(s)
        rec_pos = np.where(yt == 1)[0]
        sub = rng.choice(rec_pos, size=min(300, rec_pos.size), replace=False)
        w_hats.append(float((y[sub] == 1).mean()))
        pi_hat = float(y.mean())
        beta_hat = float(((yt == 1) & (y == 0)).sum() / max(1, (y == 0).sum()))
        beta_hats.append(beta_hat)
        rho_hats.append(beta_hat / pi_hat if pi_hat > 0 else np.nan)
        for d in DETECTOR_NAMES:
            raw = auroc(sc_map[d], yt)
            _, c = decomposition_bc(sc_map[d], y, yt)
            per[d]["raw"].append(raw)
            per[d]["c"].append(c)
            per[d]["corr"].append(correct_auroc(raw, w_hats[-1], c))
    summary = {"pi_hat": fmt([y.mean()] * len(seeds), 4),
               "beta_hat": fmt(beta_hats, 4), "rho_hat": fmt(rho_hats),
               "w_hat": fmt(w_hats), "detectors": {}}
    print(f"  estimated: pi_hat={summary['pi_hat']} beta_hat={summary['beta_hat']} "
          f"rho_hat={summary['rho_hat']} w_hat={summary['w_hat']}")
    print("  detector | raw Atilde     | c_hat          | b_hat (corr)")
    for d in DETECTOR_NAMES:
        row = {"raw": fmt(per[d]["raw"]), "c": fmt(per[d]["c"]),
               "corr": fmt(per[d]["corr"])}
        summary["detectors"][d] = row
        print(f"  {d:<9}| {row['raw']:<15}| {row['c']:<15}| {row['corr']}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, default=len(config.SEEDS))
    ap.add_argument("--max-datasets", type=int, default=None)
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--n-sets", type=int, default=5)
    args = ap.parse_args()
    seeds = config.SEEDS[:args.seeds]
    datasets = get_datasets(args.data_dir, args.synthetic,
                            args.max_datasets, args.max_n, n_sets=args.n_sets)
    print(f"[run_cached] {len(datasets)} datasets, {len(seeds)} seeds")
    cache, cleanA, timing = build_cache(datasets, seeds)
    res = {
        "e2": e2(cache, cleanA, seeds, config.RHO_GRID, config.ALPHA),
        "e3": e3(cache, cleanA, seeds, config.RHO_GRID, config.ALPHA,
                 config.REFERENCE_DETECTOR),
        "e4": e4(cache, seeds, 2.0, config.ALPHA, config.REFERENCE_DETECTOR),
        "fit_seconds": {d: fmt(timing[d], 4) for d in DETECTOR_NAMES if timing[d]},
    }
    save_json(res, os.path.join(config.RESULTS_DIR, "all_results.json"))


if __name__ == "__main__":
    main()
