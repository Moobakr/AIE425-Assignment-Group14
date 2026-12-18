"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - SHARED UTILITY: evaluation metrics (used by all tracks)
Author: kareem osama (222101196), Track C

Definitions (assignment spec, Section 6.2):
    E = set of (user, item) pairs for which a prediction is REQUESTED.
    P = subset of E for which a prediction was actually produced.
    MAE  = (1/|P|) * sum |r - r_hat|          over P only
    RMSE = sqrt( (1/|P|) * sum (r - r_hat)^2 ) over P only
    Coverage = |P| / |E| * 100
A missing prediction is represented by NaN. It is NEVER turned into 0.
"""

import numpy as np


def pearson(x, y):
    """Pearson on paired finite observations. Pass average ranks for Spearman."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 2:
        return np.nan
    a, b = a[valid], b[valid]
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / denom) if denom else np.nan


def evaluate(actual, predicted):
    """actual, predicted: 1-D arrays of the same length (one entry per requested pair).
    predicted[i] is NaN when no prediction could be made.
    Returns dict with n_requested, n_predicted, coverage_pct, mae, rmse
    (mae / rmse are NaN if nothing was predicted)."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ok = ~np.isnan(predicted)
    n_req, n_ok = len(actual), int(ok.sum())
    if n_ok == 0:
        return {"n_requested": n_req, "n_predicted": 0, "coverage_pct": 0.0,
                "mae": float("nan"), "rmse": float("nan")}
    err = actual[ok] - predicted[ok]
    return {"n_requested": n_req, "n_predicted": n_ok,
            "coverage_pct": 100.0 * n_ok / n_req,
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2)))}
