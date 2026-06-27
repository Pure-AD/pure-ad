# PURE-AD — PUrity-corrected Robust Evaluation for Anomaly Detection

Code for *The β/π Law: Label-Noise Amplification in Anomaly-Detection Evaluation*.

PURE-AD quantifies, and corrects for, how small label-error rates distort
anomaly-detection (AD) evaluation when the anomaly class is rare. The damage is
governed not by the raw majority-class error rate `β` but by the ratio
**ρ = β / π** (error rate over prevalence), through the **positive-label purity**

```
w = P(Y=1 | Ỹ=1) ≈ 1 / (1 + ρ).
```

Two regimes follow. Under **score-independent** label noise the detector ranking
is preserved but every AUROC gap shrinks by `w` (*power collapse*: methods become
statistically indistinguishable). Under **score-dependent** noise — the realistic
case, where the flagged normals are the ones that look anomalous — the attenuation
becomes detector-specific,

```
Ã ≈ w·b + (1 − w)·c,
```

where `c` is a detector's **label-bias affinity** (its tendency to rank
mislabeled normals above retained normals). A worse detector then overtakes a
better one whenever `ρ > (b₁ − b₂) / (c₂ − c₁)` (*rank reversal*). PURE-AD
estimates `w` and `c` from a small re-adjudicated audit and reports a
**purity-corrected AUROC** with confidence bands plus a resolvability verdict for
each leaderboard comparison.

## Repository layout

```
pure-ad/
├── puread/                     # core library (installable package)
│   ├── config.py               # shared seeds, ρ-grid, paths, subsampling
│   ├── metrics.py              # w, u, attenuation slope, b/c, correction
│   ├── noise.py                # seeded CCN injection (indep / dependent / soft)
│   ├── detectors.py            # 23-detector PyOD suite (+ sklearn-tags shim)
│   ├── datasets.py             # ADBench loader, synthetic Gaussians
│   └── utils.py                # mean±std reporting, I/O
├── experiments/                # reproduce the paper's experiments
│   ├── download_adbench.py     # fetch the benchmark data
│   ├── e1_synthetic.py         # E1  closed-form validation
│   ├── e2_power_collapse.py    # E2  power collapse (score-independent)
│   ├── e3_reversal.py          # E3  rank reversal (score-dependent)
│   ├── e4_audit.py             # E4  audit & correction
│   ├── run_extra.py            # E5 audit-efficiency, E6 sensitivity, E8 AUPRC
│   ├── case_study.py           # E7  real leaderboard reversal
│   ├── robustness.py           # multi-proxy + ĉ audit-budget checks
│   ├── run_cached.py           # E2–E4 from one shared score cache (fast)
│   └── run_all.py              # E1–E4 end to end
├── data/                       # downloaded benchmarks (git-ignored)
├── results/                    # JSON/CSV outputs (git-ignored)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation

```bash
pip install -e .            # installs the `puread` package + dependencies
# optional, for the neural detectors (AutoEncoder, DeepSVDD, DIF):
pip install -e ".[deep]"
```

CPU-only is sufficient. PyOD 2.0.x on scikit-learn ≥ 1.6 needs a small
`__sklearn_tags__` shim, which `puread/detectors.py` installs automatically.

## Data

```bash
python experiments/download_adbench.py        # 6-dataset eval set
python experiments/download_adbench.py --all  # + all <1MB ADBench datasets
```

## Quickstart (library)

```python
import numpy as np
from puread import (load_adbench, score_detector, inject_score_dependent,
                    purity_w, decomposition_bc, correct_auroc, auroc)

name, X, y = load_adbench("data/adbench6")[0]
s = score_detector("IForest", X, seed=0)[0]          # detector scores
yt = inject_score_dependent(y, s, rho=2.0, alpha=0.0, seed=0)  # corrupt labels
w = purity_w(y, yt)                                  # estimate purity
b, c = decomposition_bc(s, y, yt)                    # signal & affinity
print("raw AUROC", auroc(s, yt), "corrected", correct_auroc(auroc(s, yt), w, c))
```

## Reproducing the experiments

All experiments share a fixed set of 10 seeds and report **mean ± std**. E2–E4
and E7 use real ADBench data; E1, E5, E6, E8 are controlled synthetic studies.

```bash
# fast path: E2–E4 from a shared score cache, then the synthetic/extra studies
python experiments/run_cached.py --data-dir data/adbench6 --seeds 10
python experiments/run_extra.py          # E5 (audit efficiency), E6, E8 (AUPRC)
python experiments/case_study.py --name 6_cardio --ref ABOD --rho 2.0   # E7
python experiments/robustness.py         # multi-proxy + ĉ budget sensitivity

# individual experiments also run standalone, e.g.
python experiments/e1_synthetic.py
python experiments/e2_power_collapse.py --data-dir data/adbench6
```

| script | paper item | what it checks |
|---|---|---|
| `e1_synthetic.py` | E1 | closed-form attenuation `Ã = wA + (1−w)/2` |
| `e2_power_collapse.py` | E2 | slope ≈ `w`, Kendall τ, % unresolvable pairs |
| `e3_reversal.py` | E3 | reversals + Theorem-3 prediction agreement |
| `e4_audit.py` / `run_cached.py` | E4 | parameter recovery + corrected leaderboard |
| `run_extra.py` | E5, E6, E8 | audit efficiency, ρ-sensitivity, AUPRC normalization |
| `case_study.py` | E7 | real clean→noisy→corrected leaderboard |
| `robustness.py` | — | multi-proxy reversal, ĉ vs audit budget |

Outputs are written to `results/` as JSON/CSV; the printed `mean ± std` cells map
directly onto the paper's tables (`puread.utils.latex_pm` formats them for LaTeX).

## Notes on faithfulness

- Experiments set the missed-anomaly rate `α = 0`, so the negative-pool
  contamination `u = 0` exactly and the rare-class results hold without
  approximation, including at higher prevalence.
- The neural / quadratic detectors are fit on a seeded 300-point subsample for
  CPU feasibility (they still score all points); they are included for suite
  diversity rather than as tuned deep-AD baselines.

## License

MIT (see `LICENSE`).
