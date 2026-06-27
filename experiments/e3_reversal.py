"""E3 -- rank reversal under score-dependent noise.

Using a reference detector to define 'anomalous-looking' normals, we inject
score-dependent CCN, then for each detector measure the empirical signal b and
affinity c (Theorem 2), predict each pairwise ordering via Theorem 3, and
compare to the observed AUROC ordering and the clean ordering. Reports, per rho:
  * number of pairwise reversals (clean order flipped under noise),
  * Kendall tau (clean vs noisy detector ranking),
  * agreement (%) between the Theorem-3 prediction and the observed flip.
All mean +/- std over the shared seeds.
"""
import os
import argparse
import numpy as np

from puread import config
from puread.datasets import get_datasets
from puread.detectors import DETECTOR_NAMES, score_detector
from puread.noise import inject_score_dependent
from puread.metrics import (auroc, purity_w, decomposition_bc, predict_gap, kendall)
from puread.utils import mean_std, fmt, save_json


def _pair_stats(clean_A, noisy_A, w, bc):
    """Counts over detector pairs for one seed.

    Returns (n_reversals, n_pairs, n_pred_correct_on_reversed).
    """
    ndet = len(clean_A)
    n_rev = n_pairs = n_pred_ok = 0
    for i in range(ndet):
        for j in range(i + 1, ndet):
            if not (np.isfinite(clean_A[i]) and np.isfinite(clean_A[j])
                    and np.isfinite(noisy_A[i]) and np.isfinite(noisy_A[j])):
                continue
            n_pairs += 1
            clean_sign = np.sign(clean_A[i] - clean_A[j])
            obs_sign = np.sign(noisy_A[i] - noisy_A[j])
            reversed_ = (clean_sign != 0) and (obs_sign != 0) and (clean_sign != obs_sign)
            if reversed_:
                n_rev += 1
                bi, ci = bc[i]
                bj, cj = bc[j]
                pred = predict_gap(w, bi, ci, bj, cj)
                if np.sign(pred) == obs_sign:
                    n_pred_ok += 1
    return n_rev, n_pairs, n_pred_ok


def run(datasets, seeds, rho_grid, alpha, ref):
    print(f"\n=== E3: rank reversal (ref={ref}, "
          f"{len(datasets)} datasets, {len(seeds)} seeds) ===")
    agg = {rho: {"rev": [], "tau": [], "agree": []} for rho in rho_grid}

    for (name, X, y) in datasets:
        if np.unique(y).size < 2:
            continue
        clean_scores = {d: {} for d in DETECTOR_NAMES}
        clean_A = np.full((len(seeds), len(DETECTOR_NAMES)), np.nan)
        ref_scores = {}
        for si, s in enumerate(seeds):
            for di, d in enumerate(DETECTOR_NAMES):
                sc, _ = score_detector(d, X, s)
                clean_scores[d][s] = sc
                clean_A[si, di] = auroc(sc, y)
            ref_scores[s] = clean_scores.get(ref, {}).get(s)
            if ref_scores[s] is None or not np.all(np.isfinite(ref_scores[s])):
                ref_scores[s] = clean_scores[DETECTOR_NAMES[0]][s]

        for rho in rho_grid:
            revs, taus, agrees = [], [], []
            for si, s in enumerate(seeds):
                yt = inject_score_dependent(y, ref_scores[s], rho, alpha, seed=s)
                noisy_A = np.array([auroc(clean_scores[d][s], yt)
                                    for d in DETECTOR_NAMES])
                w = purity_w(y, yt)
                bc = [decomposition_bc(clean_scores[d][s], y, yt)
                      for d in DETECTOR_NAMES]
                n_rev, n_pairs, n_ok = _pair_stats(clean_A[si], noisy_A, w, bc)
                revs.append(n_rev)
                taus.append(kendall(clean_A[si], noisy_A))
                agrees.append(100.0 * n_ok / n_rev if n_rev > 0 else np.nan)
            agg[rho]["rev"].append(mean_std(revs)[0])
            agg[rho]["tau"].append(mean_std(taus)[0])
            agg[rho]["agree"].append(mean_std(agrees)[0])
        print(f"  [{name}] n={X.shape[0]} done")

    summary = {}
    print("\n  rho | #reversals  | Kendall tau   | pred/obs agree %")
    for rho in rho_grid:
        rev_s = fmt(agg[rho]["rev"], prec=2)
        tau_s = fmt(agg[rho]["tau"])
        agr_s = fmt(agg[rho]["agree"], prec=1)
        summary[rho] = {"reversals": rev_s, "tau": tau_s, "agreement_pct": agr_s}
        print(f"  {rho:<4}| {rev_s:<12}| {tau_s:<14}| {agr_s}")
    save_json(summary, os.path.join(config.RESULTS_DIR, "e3_reversal.json"))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, default=len(config.SEEDS))
    ap.add_argument("--max-datasets", type=int, default=None)
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=config.ALPHA)
    ap.add_argument("--ref", default=config.REFERENCE_DETECTOR)
    args = ap.parse_args()
    datasets = get_datasets(args.data_dir, args.synthetic,
                            args.max_datasets, args.max_n)
    run(datasets, config.SEEDS[:args.seeds], config.RHO_GRID, args.alpha, args.ref)


if __name__ == "__main__":
    main()
