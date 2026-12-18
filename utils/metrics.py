"""
Author: kareem osama (222101196), Track C
"""

import numpy as np


def evaluate(actual, predicted):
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
