"""Dataset loading.

ADBench: scans DATA_DIR for .npz files each holding arrays 'X' and 'y'
(the ADBench Classical format). If none are found, falls back to a small set of
synthetic Gaussian datasets so the pipeline still runs end-to-end.
"""
import os
import glob
import numpy as np
from scipy.stats import norm


def load_adbench(data_dir):
    out = []
    if data_dir and os.path.isdir(data_dir):
        for f in sorted(glob.glob(os.path.join(data_dir, "*.npz"))):
            try:
                d = np.load(f, allow_pickle=True)
                X = np.asarray(d["X"], float)
                y = np.asarray(d["y"], int).ravel()
                name = os.path.splitext(os.path.basename(f))[0]
                out.append((name, X, y))
            except Exception as e:
                print(f"[data] skip {f}: {e}")
    return out


def synthetic_datasets(n_sets=5, n=800, d=10, base_seed=0):
    """Gaussian-blob datasets spanning a range of prevalences."""
    rng = np.random.default_rng(base_seed)
    pis = [0.01, 0.02, 0.05, 0.10, 0.20]
    out = []
    for i in range(n_sets):
        pi = pis[i % len(pis)]
        npos = max(10, int(pi * n))
        Xneg = rng.normal(0.0, 1.0, size=(n - npos, d))
        shift = rng.normal(2.2, 0.3, size=d)
        Xpos = rng.normal(shift, 1.0, size=(npos, d))
        X = np.vstack([Xneg, Xpos])
        y = np.r_[np.zeros(n - npos), np.ones(npos)].astype(int)
        perm = rng.permutation(X.shape[0])
        out.append((f"synth_pi{pi:g}", X[perm], y[perm]))
    return out


def get_datasets(data_dir, synthetic, max_datasets=None, max_n=None,
                 n_sets=5):
    if synthetic:
        data = synthetic_datasets(n_sets=n_sets)
    else:
        data = load_adbench(data_dir)
        if not data:
            print(f"[data] no ADBench .npz under {data_dir}; using synthetic.")
            data = synthetic_datasets(n_sets=n_sets)
    if max_n is not None:
        data = [(nm, X, y) for (nm, X, y) in data if X.shape[0] <= max_n]
    if max_datasets is not None:
        data = data[:max_datasets]
    return data


def gaussian_scores_e1(A, pi, n, seed):
    """Synthetic 1-D score draw with clean AUROC == A and prevalence pi.

    The 'score' IS the sampled value, so AUROC(score, y) ~ A by construction.
    """
    rng = np.random.default_rng(seed)
    mu = np.sqrt(2.0) * norm.ppf(A)
    npos = max(10, int(pi * n))
    s_neg = rng.normal(0.0, 1.0, n - npos)
    s_pos = rng.normal(mu, 1.0, npos)
    scores = np.r_[s_neg, s_pos]
    y = np.r_[np.zeros(n - npos), np.ones(npos)].astype(int)
    return scores, y
