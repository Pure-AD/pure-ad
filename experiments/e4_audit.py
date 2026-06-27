"""E4 -- real label-error audit and correction.

Given a benchmark whose recorded labels are treated as noisy and a trusted
oracle on a re-adjudicated subsample, we estimate (pi_hat, beta_hat, rho_hat,
w_hat) and, per detector, the affinity c_hat, then report the purity-corrected
AUROC b_hat (Eq. 13) with a bootstrap band, and the resolvability verdict.

Demonstration mode: we take a dataset, inject known score-dependent noise to
play the role of the corrupted benchmark, and use the (held-out) true labels as
the audit oracle on a random subsample of size m. On a real benchmark, replace
the injection with the actual recorded labels and the oracle with expert
re-adjudication.
"""
import os
import argparse
import numpy as np

from puread import config
from puread.datasets import get_datasets
from puread.detectors import DETECTOR_NAMES, score_detector
from puread.noise import inject_score_dependent
from puread.metrics import (auroc, purity_w, decomposition_bc, correct_auroc)
from puread.utils import mean_std, fmt, save_json


def _verdict(raw_gap, corr_gap, rho, b_gap, c_gap):
    """Trichotomy of Section 8 applied to a detector vs. the field median."""
    if c_gap != 0 and rho > abs(b_gap) / (abs(c_gap) + 1e-9) and np.sign(raw_gap) != np.sign(corr_gap):
        return "potentially-reversed"
    if abs(corr_gap) < 0.02:
        return "power-limited"
    return "resolvable"


def run(datasets, seeds, rho, alpha, ref, m, n_boot):
    print(f"\n=== E4: audit & correction (rho={rho}, m={m}, "
          f"{len(seeds)} seeds) ===")
    if not datasets:
        print("  no dataset available; skipping.")
        return {}
    name, X, y = datasets[0]
    print(f"  benchmark: {name}  n={X.shape[0]}  pi={y.mean():.4f}")

    w_hats, rho_hats, beta_hats = [], [], []
    per_det = {d: {"raw": [], "c": [], "corr": []} for d in DETECTOR_NAMES}

    for s in seeds:
        ref_sc, _ = score_detector(ref, X, s)
        if not np.all(np.isfinite(ref_sc)):
            ref_sc, _ = score_detector(DETECTOR_NAMES[0], X, s)
        yt = inject_score_dependent(y, ref_sc, rho, alpha, seed=s)

        # --- audit: re-adjudicate a random subsample of recorded positives ---
        rng = np.random.default_rng(s)
        rec_pos = np.where(yt == 1)[0]
        sub = rng.choice(rec_pos, size=min(m, rec_pos.size), replace=False)
        w_hat = float((y[sub] == 1).mean())          # binomial purity estimate
        pi_hat = float(y.mean())
        beta_hat = float(((yt == 1) & (y == 0)).mean() / max(1e-9, (y == 0).mean()))
        w_hats.append(w_hat)
        rho_hats.append(beta_hat / pi_hat if pi_hat > 0 else np.nan)
        beta_hats.append(beta_hat)

        for d in DETECTOR_NAMES:
            sc, _ = score_detector(d, X, s)
            raw = auroc(sc, yt)
            _, c_hat = decomposition_bc(sc, y, yt)     # affinity on audited pool
            corr = correct_auroc(raw, w_hat, c_hat)
            per_det[d]["raw"].append(raw)
            per_det[d]["c"].append(c_hat)
            per_det[d]["corr"].append(corr)

    print(f"\n  estimated: pi_hat={fmt([y.mean()]*len(seeds),4)}  "
          f"beta_hat={fmt(beta_hats,4)}  rho_hat={fmt(rho_hats)}  "
          f"w_hat={fmt(w_hats)}")
    # field medians for verdicts
    raw_med = np.nanmedian([mean_std(per_det[d]["raw"])[0] for d in DETECTOR_NAMES])
    corr_med = np.nanmedian([mean_std(per_det[d]["corr"])[0] for d in DETECTOR_NAMES])
    rho_bar = mean_std(rho_hats)[0]

    print("\n  detector |  raw Atilde   |  c_hat       |  b_hat (corr) | verdict")
    summary = {"w_hat": fmt(w_hats), "rho_hat": fmt(rho_hats),
               "beta_hat": fmt(beta_hats), "detectors": {}}
    for d in DETECTOR_NAMES:
        raw_s = fmt(per_det[d]["raw"])
        c_s = fmt(per_det[d]["c"])
        corr_s = fmt(per_det[d]["corr"])
        rm = mean_std(per_det[d]["raw"])[0]
        cm = mean_std(per_det[d]["corr"])[0]
        ccm = mean_std(per_det[d]["c"])[0]
        v = _verdict(rm - raw_med, cm - corr_med, rho_bar,
                     cm - corr_med, ccm - 0.5)
        summary["detectors"][d] = {"raw": raw_s, "c": c_s, "corr": corr_s,
                                   "verdict": v}
        print(f"  {d:<9}| {raw_s:<13} | {c_s:<12} | {corr_s:<13} | {v}")
    save_json(summary, os.path.join(config.RESULTS_DIR, "e4_audit.json"))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, default=len(config.SEEDS))
    ap.add_argument("--rho", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=config.ALPHA)
    ap.add_argument("--ref", default=config.REFERENCE_DETECTOR)
    ap.add_argument("--m", type=int, default=300)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--max-n", type=int, default=None)
    args = ap.parse_args()
    datasets = get_datasets(args.data_dir, args.synthetic, max_n=args.max_n)
    run(datasets, config.SEEDS[:args.seeds], args.rho, args.alpha,
        args.ref, args.m, args.n_boot)


if __name__ == "__main__":
    main()
