"""Global configuration for the metric-distortion experiments.

Conventions (locked):
  * A single fixed set of 10 seeds, shared identically across every experiment,
    detector, dataset and noise level.
  * Every reported quantity -- each metric AND each wall-clock time -- is
    summarized as mean +/- std over these seeds.
"""
import os

# --- reproducibility ---------------------------------------------------------
SEEDS = list(range(10))                       # {0,...,9}, shared everywhere

# --- noise grid --------------------------------------------------------------
RHO_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]         # rho = beta / pi
ALPHA = 0.0                                   # default missed-anomaly rate

# --- E1 synthetic ------------------------------------------------------------
E1_CLEAN_A = 0.85                             # target clean AUROC
E1_N = 20000                                  # sample size per draw
E1_PI = 0.01                                  # prevalence

# --- E3 ----------------------------------------------------------------------
REFERENCE_DETECTOR = "IForest"                # defines "anomalous-looking" normals

# --- paths -------------------------------------------------------------------
_PKG = os.path.dirname(os.path.abspath(__file__))     # .../puread
_ROOT = os.path.dirname(_PKG)                         # repository root
DATA_DIR = os.environ.get("ADBENCH_DIR", os.path.join(_ROOT, "data", "adbench"))
RESULTS_DIR = os.path.join(_ROOT, "results")

# heavy detectors: subsample the training fit on large datasets for CPU
# feasibility (they still score all points). Includes the genuinely quadratic
# neighbour/kernel methods.
HEAVY_DETECTORS = {"COF", "ABOD", "OCSVM", "KDE", "LOF", "KNN",
                   "KPCA", "CBLOF", "MCD", "AE", "DeepSVDD", "DIF",
                   "CD", "SOS"}
SUBSAMPLE_N = 300
