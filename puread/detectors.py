"""The 18-detector PyOD suite (Table 1).

Each detector is constructed fresh per seed (random_state passed when the model
supports it). Heavy detectors are fit on a seeded subsample of the largest
datasets to stay CPU-feasible; they still score all points.
"""
import inspect
import time
import warnings
import numpy as np

from puread.config import HEAVY_DETECTORS, SUBSAMPLE_N

warnings.filterwarnings("ignore")


def _patch_sklearn_tags():
    """Compatibility shim for PyOD 2.0.x on scikit-learn >= 1.6.

    scikit-learn 1.6 introduced the ``__sklearn_tags__`` protocol; PyOD 2.0.5
    predates it, so detectors that route through sklearn validation raise
    'object has no attribute __sklearn_tags__'. We graft the sklearn base
    implementation onto PyOD's BaseDetector. No-op on older sklearn.
    """
    try:
        from sklearn.base import BaseEstimator
        import pyod.models.base as pod_base
        if not hasattr(BaseEstimator, "__sklearn_tags__"):
            return  # old sklearn: nothing to patch
        pod_base.BaseDetector.__sklearn_tags__ = BaseEstimator.__sklearn_tags__
    except Exception as e:  # pragma: no cover
        print(f"[detectors] sklearn-tags shim skipped: {e}")


_patch_sklearn_tags()


def _load_specs():
    specs = {}

    def add(name, modpath, clsname, kwargs=None):
        try:
            mod = __import__(modpath, fromlist=[clsname])
            specs[name] = (getattr(mod, clsname), kwargs or {})
        except Exception as e:  # pragma: no cover - environment dependent
            print(f"[detectors] skip {name}: {e}")

    add("IForest", "pyod.models.iforest", "IForest")
    add("INNE",    "pyod.models.inne",    "INNE")
    add("ECOD",    "pyod.models.ecod",    "ECOD")
    add("COPOD",   "pyod.models.copod",   "COPOD")
    add("HBOS",    "pyod.models.hbos",    "HBOS")
    add("LODA",    "pyod.models.loda",    "LODA")
    add("PCA",     "pyod.models.pca",     "PCA")
    add("KPCA",    "pyod.models.kpca",    "KPCA")
    add("MCD",     "pyod.models.mcd",     "MCD")
    add("GMM",     "pyod.models.gmm",     "GMM")
    add("KDE",     "pyod.models.kde",     "KDE")
    add("LOF",     "pyod.models.lof",     "LOF")
    add("COF",     "pyod.models.cof",     "COF")
    add("KNN",     "pyod.models.knn",     "KNN")
    add("ABOD",    "pyod.models.abod",    "ABOD", {"method": "fast"})
    add("CBLOF",   "pyod.models.cblof",   "CBLOF")
    add("OCSVM",   "pyod.models.ocsvm",   "OCSVM")
    add("CD",      "pyod.models.cd",      "CD")
    add("QMCD",    "pyod.models.qmcd",    "QMCD")
    add("SOS",     "pyod.models.sos",     "SOS")
    add("AE",      "pyod.models.auto_encoder", "AutoEncoder")
    add("DeepSVDD","pyod.models.deep_svdd",    "DeepSVDD")
    add("DIF",     "pyod.models.dif",     "DIF")
    return specs


DETECTOR_SPECS = _load_specs()
DETECTOR_NAMES = list(DETECTOR_SPECS.keys())


def _construct(cls, base_kwargs, seed, n_features=None):
    params = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in base_kwargs.items() if k in params}
    if "random_state" in params:
        kwargs["random_state"] = seed
    if "n_features" in params and n_features is not None:  # DeepSVDD
        kwargs["n_features"] = n_features
    if "verbose" in params:                                # silence deep training logs
        kwargs["verbose"] = 0
    if "epoch_num" in params:                              # AutoEncoder: cap epochs
        kwargs.setdefault("epoch_num", 20)
    if "epochs" in params:                                 # DeepSVDD: cap epochs
        kwargs.setdefault("epochs", 20)
    return cls(**kwargs)


def score_detector(name, X, seed):
    """Fit and score one detector. Returns (scores, fit_seconds).

    On failure (e.g. a detector incompatible with a dataset) returns
    (array of NaN, NaN) so the experiment loops can degrade gracefully.
    """
    if name not in DETECTOR_SPECS:
        return np.full(X.shape[0], np.nan), float("nan")
    cls, base = DETECTOR_SPECS[name]
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)

    Xfit = X
    if name in HEAVY_DETECTORS and X.shape[0] > SUBSAMPLE_N:
        idx = rng.choice(X.shape[0], SUBSAMPLE_N, replace=False)
        Xfit = X[idx]

    try:
        import os
        import contextlib
        model = _construct(cls, base, seed, n_features=X.shape[1])
        t0 = time.perf_counter()
        with open(os.devnull, "w") as _dn, contextlib.redirect_stdout(_dn):
            model.fit(Xfit)
            scores = np.asarray(model.decision_function(X), float)
        dt = time.perf_counter() - t0
        if not np.all(np.isfinite(scores)):
            scores = np.nan_to_num(scores, nan=np.nanmedian(scores))
        return scores, dt
    except Exception as e:
        print(f"[detectors] {name} failed: {e}")
        return np.full(X.shape[0], np.nan), float("nan")
