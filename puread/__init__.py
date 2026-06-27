"""PURE-AD: PUrity-corrected Robust Evaluation for Anomaly Detection.

A small library for auditing and correcting anomaly-detection evaluation under
label noise and base-rate rarity. It implements the quantities of the "beta/pi
law":

  * purity        w = P(Y=1 | Yt=1) ~ 1/(1+rho),  rho = beta/pi
  * affinity      c = P(spurious-positive > retained-normal)  (label-bias)
  * correction    b_hat = (Atilde - (1-w) c) / w   (purity-corrected AUROC)

and the class-conditional / score-dependent label-noise injection used to study
power collapse and rank reversal.

Typical use::

    from puread.metrics import purity_w, correct_auroc
    from puread.noise import inject_score_independent, inject_score_dependent
    from puread.detectors import score_detector, DETECTOR_NAMES
    from puread.datasets import load_adbench
"""

__version__ = "0.1.0"

from puread import config  # noqa: F401
from puread.metrics import (  # noqa: F401
    auroc,
    purity_w,
    negative_u,
    theoretical_w,
    attenuation_slope,
    kendall,
    decomposition_bc,
    predict_gap,
    correct_auroc,
)
from puread.noise import (  # noqa: F401
    inject_score_independent,
    inject_score_dependent,
    inject_score_dependent_soft,
)
from puread.detectors import DETECTOR_NAMES, score_detector  # noqa: F401
from puread.datasets import load_adbench, get_datasets, gaussian_scores_e1  # noqa: F401

__all__ = [
    "config",
    "auroc", "purity_w", "negative_u", "theoretical_w", "attenuation_slope",
    "kendall", "decomposition_bc", "predict_gap", "correct_auroc",
    "inject_score_independent", "inject_score_dependent",
    "inject_score_dependent_soft",
    "DETECTOR_NAMES", "score_detector",
    "load_adbench", "get_datasets", "gaussian_scores_e1",
]
