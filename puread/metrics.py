"""Estimands tied to the theory.

  * auroc            : observed AUROC against (possibly noisy) labels
  * purity_w         : w = P(Y=1 | Yt=1), the positive-label purity (Lemma 1)
  * negative_u       : u = P(Y=1 | Yt=0), negative-pool contamination
  * attenuation_slope: slope of (Atilde - 1/2) on (A - 1/2) across detectors
                       (Corollary 1 predicts it equals w)
  * kendall          : rank agreement between clean and noisy detector orderings
  * decomposition_bc : empirical b = P(F1+ > F0-), c = P(G > F0-) (Theorem 2)
  * predict_gap      : w*(b1-b2) + (1-w)*(c1-c2) (Theorem 3)
  * correct_auroc    : purity-corrected AUROC  b_hat = (Atilde-(1-w)c)/w  (Eq. 13)
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import kendalltau


def auroc(scores, labels):
    scores = np.asarray(scores, float)
    labels = np.asarray(labels)
    if scores.size == 0 or not np.all(np.isfinite(scores)):
        return float("nan")
    if np.unique(labels).size < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def purity_w(y_true, y_tilde):
    pos = np.asarray(y_tilde) == 1
    if pos.sum() == 0:
        return float("nan")
    return float((np.asarray(y_true)[pos] == 1).mean())


def negative_u(y_true, y_tilde):
    neg = np.asarray(y_tilde) == 0
    if neg.sum() == 0:
        return float("nan")
    return float((np.asarray(y_true)[neg] == 1).mean())


def theoretical_w(rho):
    return 1.0 / (1.0 + rho)


def attenuation_slope(clean_A, noisy_A):
    """Least-squares slope of (noisy-0.5) on (clean-0.5) across detectors."""
    x = np.asarray(clean_A, float) - 0.5
    y = np.asarray(noisy_A, float) - 0.5
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return float("nan")
    A = np.vstack([x[m], np.ones(m.sum())]).T
    sol, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return float(sol[0])


def kendall(order_a, order_b):
    x = np.asarray(order_a, float)
    y = np.asarray(order_b, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return float("nan")
    t, _ = kendalltau(x[m], y[m])
    return float(t)


def decomposition_bc(scores, y_true, y_tilde):
    """Empirical b and c of Theorem 2 from an injected dataset.

    Pools (by (y_true, y_tilde)):
      F1+ retained anomalies (1,1);  G spurious positives (0,1);
      F0- retained normals   (0,0);  H missed anomalies  (1,0).
    b = P(F1+ > F0-);  c = P(G > F0-).
    """
    scores = np.asarray(scores, float)
    y_true = np.asarray(y_true)
    y_tilde = np.asarray(y_tilde)
    F1p = scores[(y_true == 1) & (y_tilde == 1)]
    G = scores[(y_true == 0) & (y_tilde == 1)]
    F0m = scores[(y_true == 0) & (y_tilde == 0)]

    def _prob_gt(a, b):
        if a.size == 0 or b.size == 0:
            return float("nan")
        sc = np.r_[a, b]
        if not np.all(np.isfinite(sc)):
            return float("nan")
        lab = np.r_[np.ones(a.size), np.zeros(b.size)]
        return float(roc_auc_score(lab, sc))

    return _prob_gt(F1p, F0m), _prob_gt(G, F0m)


def predict_gap(w, b1, c1, b2, c2):
    """Theorem 3 predicted observed-AUROC gap between detector 1 and 2."""
    return w * (b1 - b2) + (1.0 - w) * (c1 - c2)


def correct_auroc(noisy_A, w, c):
    """Purity-corrected AUROC, Eq. (13):  b_hat = (Atilde - (1-w) c) / w."""
    if not (w == w) or w <= 0:
        return float("nan")
    return float((noisy_A - (1.0 - w) * c) / w)
