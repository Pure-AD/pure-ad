"""Seeded class-conditional label-noise injection.

Both protocols produce a noisy label vector that is an exact deterministic
function of the seed, so every detector is evaluated on identical corrupted
labels at a given seed.

Target spurious rate: beta = rho * pi, where pi is the empirical prevalence.
"""
import numpy as np


def target_beta(y, rho):
    pi = float(np.mean(np.asarray(y) == 1))
    return rho * pi, pi


def inject_score_independent(y, rho, alpha, seed):
    """Score-INDEPENDENT CCN (E2): flips chosen uniformly at random."""
    y = np.asarray(y).astype(int)
    beta, _ = target_beta(y, rho)
    rng = np.random.default_rng(seed)
    yt = y.copy()
    neg = np.where(y == 0)[0]
    pos = np.where(y == 1)[0]
    yt[neg[rng.random(neg.size) < beta]] = 1          # normals -> spurious anomaly
    yt[pos[rng.random(pos.size) < alpha]] = 0          # anomalies -> missed
    return yt


def inject_score_dependent(y, ref_scores, rho, alpha, seed):
    """Score-DEPENDENT CCN (E3): flip the highest-scoring normals.

    Spurious positives are exactly the 'anomalous-looking' normals (top-beta
    quantile of the reference score among true normals); missed anomalies are
    the lowest-scoring true anomalies.
    """
    y = np.asarray(y).astype(int)
    ref_scores = np.asarray(ref_scores, float)
    beta, _ = target_beta(y, rho)
    yt = y.copy()
    neg = np.where(y == 0)[0]
    pos = np.where(y == 1)[0]

    k = int(round(beta * neg.size))
    if k > 0:
        order = neg[np.argsort(ref_scores[neg])[::-1]]  # highest first
        yt[order[:k]] = 1
    ka = int(round(alpha * pos.size))
    if ka > 0:
        order = pos[np.argsort(ref_scores[pos])]        # lowest first
        yt[order[:ka]] = 0
    # seed kept in signature for protocol symmetry / future tie-breaking
    _ = seed
    return yt


def inject_score_dependent_soft(y, ref_scores, rho, alpha, seed, gamma=8.0):
    """Graded score-dependent CCN: a normal's flip probability rises smoothly
    (logistic in its score rank) instead of a hard top-beta truncation. The
    logistic threshold is calibrated by bisection so the expected flip rate
    equals beta = rho*pi, giving the same marginal noise as the hard protocol
    but a smooth beta(s).
    """
    y = np.asarray(y).astype(int)
    ref_scores = np.asarray(ref_scores, float)
    beta, _ = target_beta(y, rho)
    rng = np.random.default_rng(seed)
    yt = y.copy()
    neg = np.where(y == 0)[0]
    pos = np.where(y == 1)[0]

    if beta > 0 and neg.size > 0:
        r = ref_scores[neg].argsort().argsort() / max(1, neg.size - 1)  # rank in [0,1]
        lo, hi = -20.0, 20.0
        for _ in range(40):                       # bisection on threshold t
            t = 0.5 * (lo + hi)
            p = 1.0 / (1.0 + np.exp(-gamma * (r - t)))
            if p.mean() > beta:
                lo = t
            else:
                hi = t
        p = 1.0 / (1.0 + np.exp(-gamma * (r - 0.5 * (lo + hi))))
        yt[neg[rng.random(neg.size) < p]] = 1
    ka = int(round(alpha * pos.size))
    if ka > 0:
        order = pos[np.argsort(ref_scores[pos])]
        yt[order[:ka]] = 0
    return yt
