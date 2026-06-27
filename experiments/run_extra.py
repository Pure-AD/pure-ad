"""Two additional faithful synthetic experiments requested in review.

E5 -- audit sample-efficiency: error of the purity estimate w_hat (and the
      resulting corrected-AUROC error) as a function of the audited subsample
      size m. Validates the "few hundred labels" claim.

E6 -- pi-vs-beta sensitivity: observed AUROC at fixed clean A, sweeping the
      prevalence pi for several fixed majority-error rates beta. Shows the
      distortion is governed by rho = beta/pi, not beta alone (curves collapse
      when re-plotted against rho).

Both use the 1-D Gaussian score model (no detector fits), so they are fast and
exactly controlled. Mean +/- std over the shared seeds.
"""
import os
import numpy as np

from puread import config
from sklearn.metrics import average_precision_score
from puread.datasets import gaussian_scores_e1
from puread.noise import inject_score_independent
from puread.metrics import auroc, purity_w, correct_auroc
from puread.utils import mean_std, fmt, save_json


def e5_audit_efficiency(seeds, A=0.85, pi=0.02, rho=2.0, n=40000,
                        m_grid=(50, 100, 200, 300, 500, 1000)):
    print("\n=== E5: audit sample-efficiency ===")
    w_true = 1.0 / (1.0 + rho)
    rows = {}
    for m in m_grid:
        w_err, b_err = [], []
        for s in seeds:
            scores, y = gaussian_scores_e1(A, pi, n, seed=s)
            yt = inject_score_independent(y, rho, config.ALPHA, seed=s)
            At = auroc(scores, yt)
            rec_pos = np.where(yt == 1)[0]
            rng = np.random.default_rng(1000 + s)
            sub = rng.choice(rec_pos, size=min(m, rec_pos.size), replace=False)
            w_hat = float((y[sub] == 1).mean())
            # score-independent: c = 1/2, so corrected = de-attenuation
            b_hat = correct_auroc(At, w_hat, 0.5)
            b_full = correct_auroc(At, purity_w(y, yt), 0.5)
            w_err.append(abs(w_hat - w_true))
            b_err.append(abs(b_hat - b_full))
        rows[m] = {"w_abs_err": fmt(w_err, 4), "bhat_abs_err": fmt(b_err, 4),
                   "binom_sd": round(float(np.sqrt(w_true * (1 - w_true) / m)), 4)}
        print(f"  m={m:<5} |w-w*|={rows[m]['w_abs_err']}  "
              f"|b_hat err|={rows[m]['bhat_abs_err']}  "
              f"(binom sd {rows[m]['binom_sd']})")
    return {"w_true": w_true, "by_m": rows}


def e6_sensitivity(seeds, A=0.85, n=40000,
                   pi_grid=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2),
                   beta_grid=(0.005, 0.01, 0.02, 0.05)):
    print("\n=== E6: pi-vs-beta sensitivity (clean A=0.85) ===")
    table = {}
    print("  beta \\ pi : " + "  ".join(f"{p:>5}" for p in pi_grid))
    for beta in beta_grid:
        line = []
        for pi in pi_grid:
            rho = beta / pi
            vals = []
            for s in seeds:
                scores, y = gaussian_scores_e1(A, pi, n, seed=s)
                yt = inject_score_independent(y, rho, config.ALPHA, seed=s)
                vals.append(auroc(scores, yt))
            m, _ = mean_std(vals)
            line.append(m)
            table[(beta, pi)] = round(float(m), 3)
        print(f"  beta={beta:<6}: " + "  ".join(f"{v:5.3f}" for v in line))
    # also print collapse-vs-rho check
    print("\n  (same points re-keyed by rho=beta/pi):")
    pts = sorted(((beta / pi, v) for (beta, pi), v in table.items()))
    for rho, v in pts:
        print(f"    rho={rho:6.3f}  Atilde={v:.3f}")
    return {str(k): v for k, v in table.items()}


def e8_auprc(seeds, A=0.85, pi=0.02, n=40000,
             rho_grid=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0)):
    """AUPRC under score-independent noise vs rho (Proposition 2).

    Reports raw AUPRC, the no-skill floor (observed prevalence pi_tilde), and the
    prevalence-normalized lift (AUPRC - pi_tilde)/(1 - pi_tilde). The raw value
    drifts with rho because its floor moves; the normalized lift is stable.
    """
    print("\n=== E8: AUPRC distortion vs rho (clean A=0.85, pi=0.02) ===")
    rows = {}
    print("  rho   raw-AUPRC        floor pi~   norm-lift")
    for rho in rho_grid:
        ap, floor, lift = [], [], []
        for s in seeds:
            scores, y = gaussian_scores_e1(A, pi, n, seed=s)
            yt = inject_score_independent(y, rho, config.ALPHA, seed=s) if rho > 0 else y
            pit = float(yt.mean())
            a = average_precision_score(yt, scores)
            ap.append(a); floor.append(pit)
            lift.append((a - pit) / (1 - pit))
        rows[rho] = {"auprc": fmt(ap, 3), "floor": fmt(floor, 3),
                     "norm_lift": fmt(lift, 3)}
        print(f"  {rho:<5} {rows[rho]['auprc']:<16} {rows[rho]['floor']:<11} "
              f"{rows[rho]['norm_lift']}")
    return rows


def main():
    seeds = config.SEEDS
    res = {"e5": e5_audit_efficiency(seeds), "e6": e6_sensitivity(seeds),
           "e8": e8_auprc(seeds)}
    save_json(res, os.path.join(config.RESULTS_DIR, "extra_results.json"))


if __name__ == "__main__":
    main()
