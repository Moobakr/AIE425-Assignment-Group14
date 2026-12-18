"""AIE425 Group 14 | Track D | Section 2 Part 2
Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

Item-based CF using the shared sparse training matrix and evaluation split.
"""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "user_based"))
import ubcf
from similarity import MIN_OVERLAP, discount


def adjusted_cosine(rm, i):
    """Lecture 7. Accumulate both norms over the SAME common raters.

    Every stored entry of a target rater contributes once to its item's
    accumulator, including observed ratings equal to the user's mean.
    """
    start, stop = rm.R_csc.indptr[i:i+2]
    users = rm.R_csc.indices[start:stop]
    x = rm.R_csc.data[start:stop] - rm.mean[users]
    rows = rm.Rc[users]
    y = rows.data
    x = np.repeat(x, np.diff(rows.indptr))
    cols = rows.indices
    size = len(rm.item_ids)
    n = np.bincount(cols, minlength=size)
    dot = np.bincount(cols, weights=x*y, minlength=size)
    xx = np.bincount(cols, weights=x*x, minlength=size)
    yy = np.bincount(cols, weights=y*y, minlength=size)
    denom = np.sqrt(xx) * np.sqrt(yy)
    sim = np.full(size, np.nan)
    valid = (n >= MIN_OVERLAP) & (denom > 1e-12)
    np.divide(dot, denom, out=sim, where=valid)
    sim[i] = np.nan
    return np.clip(sim, -1, 1), n


def predict(rm, u, neighbors, weights):
    """Intersect the pre-ranked list with observed training items, without backfill."""
    lo, hi = rm.R.indptr[u:u+2]
    rated = rm.R.indices[lo:hi]
    _, a, b = np.intersect1d(neighbors, rated, assume_unique=True, return_indices=True)
    if not len(a):
        return np.nan, a
    w = weights[a]
    centered = rm.R.data[lo:hi][b] - rm.mean[u]
    return rm.mean[u] + np.dot(w, centered) / w.sum(), a


class ItemModel:
    """Cache one score and overlap vector per distinct requested item."""
    def __init__(self, setting):
        self.setting = setting
        self.rm = setting.rm
        start = perf_counter()
        self.cache = {i: adjusted_cosine(self.rm, i) for i in np.unique(setting.ev_i)}
        self.sim_seconds = perf_counter() - start

    def rank(self, beta, k):
        ranked = {}
        for i, (sim, n) in self.cache.items():
            scores = sim if beta is None else discount(sim, n, beta)
            # Sorted item indices give the same deterministic tie rule as Part 1.
            ranked[i] = ubcf.top_global(scores, n, k)
        return ranked

    def run(self, beta, k):
        start = perf_counter()
        ranked = self.rank(beta, k)
        raw = np.full(len(self.setting.ev), np.nan)
        used = np.zeros(len(raw), dtype=int)
        evidence = []
        for j, (u, i) in enumerate(zip(self.setting.ev_u, self.setting.ev_i)):
            ids, weights, counts = ranked[i]
            raw[j], a = predict(self.rm, u, ids, weights)
            used[j] = len(a)
            evidence.append((ids[a], weights[a], counts[a]))
        return raw, used, ranked, evidence, perf_counter() - start
