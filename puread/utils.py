"""Reporting helpers: mean +/- std formatting and result persistence."""
import os
import json
import numpy as np


def mean_std(values):
    """Mean and population std over a list, ignoring NaNs."""
    v = np.asarray([x for x in values if x == x], dtype=float)  # x==x drops NaN
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std())


def fmt(values, prec=3):
    """Format an iterable of per-seed values as 'mean +/- std'."""
    m, s = mean_std(values)
    if m != m:
        return "--"
    return f"{m:.{prec}f} +/- {s:.{prec}f}"


def latex_pm(values, prec=3):
    """Format as a LaTeX '$mean \\pm std$' cell for pasting into tables."""
    m, s = mean_std(values)
    if m != m:
        return r"\tbd"
    return f"${m:.{prec}f} \\pm {s:.{prec}f}$"


def ensure_results_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path):
    ensure_results_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    print(f"[saved] {path}")


def save_table_csv(rows, header, path):
    ensure_results_dir(os.path.dirname(path))
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"[saved] {path}")
