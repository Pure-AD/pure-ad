"""Robustness checks requested by reviewers (cardio, rho=2).

(1) Multi-proxy: repeat the E7 score-dependent corruption with several proxy
    detectors; report clean-vs-noisy and clean-vs-corrected Kendall tau and the
    pairwise reversal count. Shows the reversal/repair is not proxy-specific.
(2) Audit-budget sensitivity for the affinity c: vary the audit size m and
    measure |c_hat - c_full| and the Kendall tau of the m-budget corrected
    ranking against the full-audit corrected ranking.
"""
import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from puread import config
from puread.datasets import load_adbench
from puread.detectors import DETECTOR_NAMES, score_detector
from puread.noise import inject_score_dependent
from puread.metrics import auroc, purity_w, correct_auroc


def _c_full(scv, y, yt):
    G = scv[(y == 0) & (yt == 1)]
    F0m = scv[(y == 0) & (yt == 0)]
    if G.size == 0 or F0m.size == 0:
        return 0.5
    return roc_auc_score(np.r_[np.ones(G.size), np.zeros(F0m.size)], np.r_[G, F0m])


def main(name="6_cardio", rho=2.0):
    d = {n: (X, y) for n, X, y in load_adbench("data/adbench6")}
    X, y = d[name]
    seeds = config.SEEDS
    sc = {s: {dn: score_detector(dn, X, s)[0] for dn in DETECTOR_NAMES} for s in seeds}
    cleanA = np.array([np.mean([auroc(sc[s][dn], y) for s in seeds]) for dn in DETECTOR_NAMES])

    print(f"=== Multi-proxy robustness ({name}, rho={rho}) ===")
    print("proxy     | tau(clean,noisy) | tau(clean,corr) | #reversals")
    for ref in ["IForest", "ABOD", "KNN", "LOF", "HBOS", "KDE"]:
        tn, tc, rv = [], [], []
        for s in seeds:
            yt = inject_score_dependent(y, sc[s][ref], rho, 0.0, seed=s)
            w = purity_w(y, yt)
            noisy = np.array([auroc(sc[s][dn], yt) for dn in DETECTOR_NAMES])
            corr = np.array([correct_auroc(noisy[i], w, _c_full(sc[s][DETECTOR_NAMES[i]], y, yt))
                             for i in range(len(DETECTOR_NAMES))])
            tn.append(kendalltau(cleanA, noisy)[0]); tc.append(kendalltau(cleanA, corr)[0])
            r = sum(1 for i in range(len(DETECTOR_NAMES)) for j in range(i + 1, len(DETECTOR_NAMES))
                    if cleanA[i] != cleanA[j] and np.sign(cleanA[i] - cleanA[j]) != np.sign(noisy[i] - noisy[j]))
            rv.append(r)
        print(f"{ref:9s} | {np.mean(tn):.2f} +/- {np.std(tn):.2f}     | "
              f"{np.mean(tc):.2f} +/- {np.std(tc):.2f}    | {np.mean(rv):.0f}")

    print(f"\n=== Affinity audit-budget sensitivity ({name}, ABOD proxy) ===")
    print(" m   | |c_hat - c_full|     | tau(corr_m, corr_full)")
    for m in [50, 100, 200, 300, 500]:
        cerr, taus = [], []
        for s in seeds:
            yt = inject_score_dependent(y, sc[s]["ABOD"], rho, 0.0, seed=s)
            w = purity_w(y, yt)
            rng = np.random.default_rng(2000 + s)
            Gi = np.where((y == 0) & (yt == 1))[0]
            Ni = np.where((y == 0) & (yt == 0))[0]
            gi = rng.choice(Gi, min(m, Gi.size), replace=False)
            ni = rng.choice(Ni, min(m, Ni.size), replace=False)
            cf, cm = [], []
            for dn in DETECTOR_NAMES:
                v = sc[s][dn]
                cf.append(_c_full(v, y, yt))
                lab = np.r_[np.ones(gi.size), np.zeros(ni.size)]
                cm.append(roc_auc_score(lab, np.r_[v[gi], v[ni]]))
            cf, cm = np.array(cf), np.array(cm)
            At = np.array([auroc(sc[s][dn], yt) for dn in DETECTOR_NAMES])
            corrf = (At - (1 - w) * cf) / w
            corrm = (At - (1 - w) * cm) / w
            cerr.append(np.mean(np.abs(cm - cf)))
            taus.append(kendalltau(corrm, corrf)[0])
        print(f"{m:4d} | {np.mean(cerr):.3f} +/- {np.std(cerr):.3f}        | "
              f"{np.mean(taus):.3f} +/- {np.std(taus):.3f}")


if __name__ == "__main__":
    main()
