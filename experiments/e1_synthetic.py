"""E1 -- closed-form validation (synthetic).

Validates Theorem 1 / Eq. (9):  Atilde = w A + (1-w)/2  under score-independent
CCN. Reports, per rho, the observed Atilde and its absolute deviation from the
prediction, as mean +/- std over the shared seeds.
"""
import os
import argparse
import numpy as np

from puread import config
from puread.datasets import gaussian_scores_e1
from puread.noise import inject_score_independent
from puread.metrics import auroc, purity_w, theoretical_w
from puread.utils import mean_std, fmt, save_table_csv


def run(seeds, rho_grid, clean_A, pi, n, alpha):
    print(f"\n=== E1: synthetic closed-form validation "
          f"(A={clean_A}, pi={pi}, n={n}, {len(seeds)} seeds) ===")
    header = ["rho", "w_theory", "w_emp", "predicted_Atilde",
              "observed_Atilde", "abs_deviation"]
    rows = []
    for rho in rho_grid:
        obs, pred, dev, wemp = [], [], [], []
        for s in seeds:
            scores, y = gaussian_scores_e1(clean_A, pi, n, seed=s)
            A_clean = auroc(scores, y)
            yt = inject_score_independent(y, rho, alpha, seed=s)
            w = purity_w(y, yt)
            At = auroc(scores, yt)
            pr = w * A_clean + (1 - w) * 0.5
            obs.append(At)
            pred.append(pr)
            dev.append(abs(At - pr))
            wemp.append(w)
        rows.append([
            rho, round(theoretical_w(rho), 3), fmt(wemp),
            fmt(pred), fmt(obs), fmt(dev, prec=4),
        ])
        print(f"  rho={rho:<5} w~={theoretical_w(rho):.2f}  "
              f"obs={fmt(obs)}  pred={fmt(pred)}  |dev|={fmt(dev, 4)}")
    out = os.path.join(config.RESULTS_DIR, "e1_synthetic.csv")
    save_table_csv(rows, header, out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(config.SEEDS))
    ap.add_argument("--n", type=int, default=config.E1_N)
    ap.add_argument("--clean-A", type=float, default=config.E1_CLEAN_A)
    ap.add_argument("--pi", type=float, default=config.E1_PI)
    ap.add_argument("--alpha", type=float, default=config.ALPHA)
    args = ap.parse_args()
    run(config.SEEDS[:args.seeds], config.RHO_GRID,
        args.clean_A, args.pi, args.n, args.alpha)


if __name__ == "__main__":
    main()
