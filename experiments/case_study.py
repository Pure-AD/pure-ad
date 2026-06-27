"""E7 -- real-data leaderboard-reversal case study.

For one named ADBench dataset, rank the detector suite by clean AUROC, then
inject score-dependent label noise (flip the top-scoring normals of a reference
detector, the 'labeler proxy') and re-rank by the corrupted AUROC. We report the
clean vs. corrupted leaderboard, the rank each detector moves to, and the
purity-corrected AUROC -- demonstrating on real data that a genuinely worse
detector can climb the leaderboard purely through label-bias affinity.
"""
import os
import argparse
import numpy as np

from puread import config
from puread.datasets import load_adbench
from puread.detectors import DETECTOR_NAMES, score_detector
from puread.noise import inject_score_dependent
from puread.metrics import auroc, purity_w, decomposition_bc, correct_auroc
from puread.utils import mean_std, save_json


def run(ds_path, name, ref, rho, seeds):
    data = {n: (X, y) for (n, X, y) in load_adbench(ds_path)}
    if name not in data:
        name = sorted(data)[0]
    X, y = data[name]
    print(f"=== E7 case study: {name}  n={X.shape[0]} pi={y.mean():.4f} "
          f"ref={ref} rho={rho} ===")

    clean, noisy, bb, cc, ww = ({d: [] for d in DETECTOR_NAMES} for _ in range(5))
    for s in seeds:
        sc = {d: score_detector(d, X, s)[0] for d in DETECTOR_NAMES}
        ref_sc = sc[ref] if np.all(np.isfinite(sc.get(ref, [np.nan]))) else sc[DETECTOR_NAMES[0]]
        yt = inject_score_dependent(y, ref_sc, rho, config.ALPHA, seed=s)
        w = purity_w(y, yt)
        for d in DETECTOR_NAMES:
            clean[d].append(auroc(sc[d], y))
            At = auroc(sc[d], yt)
            noisy[d].append(At)
            b, c = decomposition_bc(sc[d], y, yt)
            bb[d].append(b); cc[d].append(c); ww[d].append(w)

    rows = []
    for d in DETECTOR_NAMES:
        rows.append({
            "det": d,
            "clean": mean_std(clean[d])[0], "clean_sd": mean_std(clean[d])[1],
            "noisy": mean_std(noisy[d])[0], "noisy_sd": mean_std(noisy[d])[1],
            "c": mean_std(cc[d])[0],
            "corr": mean_std([correct_auroc(a, w, c)
                              for a, w, c in zip(noisy[d], ww[d], cc[d])])[0],
        })
    clean_rank = {r["det"]: i + 1 for i, r in
                  enumerate(sorted(rows, key=lambda r: -r["clean"]))}
    noisy_rank = {r["det"]: i + 1 for i, r in
                  enumerate(sorted(rows, key=lambda r: -r["noisy"]))}
    for r in rows:
        r["clean_rank"] = clean_rank[r["det"]]
        r["noisy_rank"] = noisy_rank[r["det"]]
        r["move"] = r["clean_rank"] - r["noisy_rank"]

    rows.sort(key=lambda r: r["clean_rank"])
    print(f"\n{'detector':8s} {'cleanA':>7s} {'rk':>3s} | {'noisyA':>7s} {'rk':>3s} "
          f"{'move':>5s} | {'c':>5s} {'corr':>6s}")
    for r in rows:
        mv = f"{r['move']:+d}" if r["move"] else " 0"
        print(f"{r['det']:8s} {r['clean']:7.3f} {r['clean_rank']:3d} | "
              f"{r['noisy']:7.3f} {r['noisy_rank']:3d} {mv:>5s} | "
              f"{r['c']:5.3f} {r['corr']:6.3f}")

    # headline reversal: largest climber that overtakes a genuinely better detector
    climbers = [r for r in rows if r["move"] > 0]
    if climbers:
        top = max(climbers, key=lambda r: r["move"])
        overtaken = [r["det"] for r in rows
                     if r["clean_rank"] < top["clean_rank"]
                     and r["noisy_rank"] > top["noisy_rank"]]
        print(f"\nHeadline: {top['det']} rises clean #{top['clean_rank']} -> "
              f"noisy #{top['noisy_rank']} (c={top['c']:.2f}), overtaking "
              f"{', '.join(overtaken) if overtaken else '(none)'}.")
    save_json({"dataset": name, "n": int(X.shape[0]), "pi": float(y.mean()),
               "ref": ref, "rho": rho, "rows": rows},
              os.path.join(config.RESULTS_DIR, "e7_case_study.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/adbench_eval")
    ap.add_argument("--name", default="6_cardio")
    ap.add_argument("--ref", default="IForest")
    ap.add_argument("--rho", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, default=len(config.SEEDS))
    args = ap.parse_args()
    run(args.data_dir, args.name, args.ref, args.rho, config.SEEDS[:args.seeds])


if __name__ == "__main__":
    main()
