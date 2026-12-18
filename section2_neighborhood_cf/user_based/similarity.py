"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 2 Part 1 (user-based CF)
Author: kareem osama (222101196)

User-user similarity: raw cosine, mean-centered cosine (MCS), Pearson (PCC),
plus the significance-weighting discount factor.  All maths is written by hand;
scipy.sparse is used ONLY as a container for the rating matrix (data handling).
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_OVERLAP = 2


class RatingMatrix:
    """Sparse user x item training matrix.  Missing entries are NOT stored,
    so a missing rating can never be mistaken for a zero rating."""

    def __init__(self, train_df):
        self.user_ids = np.sort(train_df.user_id.unique())
        self.item_ids = np.sort(train_df.item_id.unique())
        self.u_index = {u: k for k, u in enumerate(self.user_ids)}
        self.i_index = {i: k for k, i in enumerate(self.item_ids)}
        rows = train_df.user_id.map(self.u_index).to_numpy()
        cols = train_df.item_id.map(self.i_index).to_numpy()
        vals = train_df.rating.to_numpy(dtype=float)
        shape = (len(self.user_ids), len(self.item_ids))
        self.R = sp.csr_matrix((vals, (rows, cols)), shape=shape)      # ratings
        self.M = sp.csr_matrix((np.ones_like(vals), (rows, cols)), shape=shape)  # 1 = observed
        self.R_csc = self.R.tocsc()                                    # fast per-item column access
        self.n_ratings = np.asarray(self.M.sum(axis=1)).ravel()
        self.mean = np.asarray(self.R.sum(axis=1)).ravel() / self.n_ratings  # full-history mean
        # centered matrix (MCS): observed entries only, full-history mean subtracted
        Rc = self.R.copy()
        Rc.data = Rc.data - np.repeat(self.mean, np.diff(Rc.indptr))
        self.Rc = Rc
        # squared matrices, pre-computed once (used in every similarity call)
        self.R2 = self.R.multiply(self.R).tocsr()
        self.Rc2 = self.Rc.multiply(self.Rc).tocsr()


def _finish(num, den_u, den_v, n):
    """cos = num / (sqrt(den_u) * sqrt(den_v)); NaN where undefined."""
    den = np.sqrt(den_u) * np.sqrt(den_v)
    out = np.full(len(num), np.nan)
    ok = (n >= MIN_OVERLAP) & (den > 1e-12)
    out[ok] = num[ok] / den[ok]
    return np.clip(out, -1.0, 1.0)  # remove tiny floating-point overshoot; NaN stays NaN


def similarity_to_all(rm, u_row, method):
    
    Mu = rm.M[u_row].toarray().ravel()           # 1 where target rated
    n = rm.M @ Mu                                 # |P| for every candidate

    if method == "cosine":
        ru = rm.R[u_row].toarray().ravel()
        num = rm.R @ ru
        den_u = rm.M @ (ru ** 2)                  # sum over P of r_u^2
        den_v = rm.R2 @ Mu          # sum over P of r_v^2
        sim = _finish(num, den_u, den_v, n)
    elif method == "mcs":
        cu = rm.Rc[u_row].toarray().ravel()       # target centered (full mean), 0 where unrated
        num = rm.Rc @ cu
        den_u = rm.M @ (cu ** 2)
        den_v = rm.Rc2 @ Mu
        sim = _finish(num, den_u, den_v, n)
    elif method == "pcc":
        ru = rm.R[u_row].toarray().ravel()
        s_u = rm.M @ ru                           # sum_P r_u
        s_v = rm.R @ Mu                           # sum_P r_v
        s_uv = rm.R @ ru
        s_uu = rm.M @ (ru ** 2)
        s_vv = rm.R2 @ Mu
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = s_uv - s_u * s_v / n            # = sum_P (r_u - mean_P)(r_v - mean_P)
            var_u = s_uu - s_u ** 2 / n
            var_v = s_vv - s_v ** 2 / n
        sim = _finish(cov, np.maximum(var_u, 0), np.maximum(var_v, 0), n)
    else:
        raise ValueError("method must be 'cosine', 'mcs' or 'pcc'")
    sim[u_row] = np.nan
    return sim, n


def discount(sim, n_common, beta):
    """Significance weighting DS = sim * min(n, beta)/beta.  NaN stays NaN."""
    return sim * (np.minimum(n_common, beta) / beta)
