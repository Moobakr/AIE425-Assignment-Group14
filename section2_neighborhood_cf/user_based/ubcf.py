"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 2 Part 1 (user-based CF)
Author: kareem osama (222101196)

SHARED CORE of the user-based CF experiments (used by cs1, cs2, cs3, question
evidence, and later by Section 3 clustering).  Contains:
  * data loading (the group's shared split files, read-only)
  * Setting      - one train matrix + the evaluation pairs of the 30 target users
  * neighbour selection (global top-N list, and per-item top-k)
  * prediction equations
  * run_config   - predictions for every evaluation pair for one configuration

Prediction equations (Lecture 6; neighbours = positive similarity, k = maximum):
  raw cosine : pred(u,i) = sum_v s(u,v) r_vi                       / sum_v s(u,v)
  MCS / PCC  : pred(u,i) = mean_u + sum_v s(u,v) (r_vi - mean_v)   / sum_v s(u,v)
  mean_u, mean_v = average of the user's ALL training ratings.
  Neighbours of (u,i) = the k users with the largest (possibly discounted)
  positive similarity AMONG USERS WHO RATED ITEM i in training.
  No neighbour with positive similarity -> NO prediction (NaN), never 0.
  Predictions are clipped to [1, 5] before MAE/RMSE; raw values are kept.
Tie-breaking (deterministic): larger similarity, then larger number of
co-rated items, then smaller user id.  No random numbers are used in this part.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "utils"))
from similarity import RatingMatrix, similarity_to_all, discount  # noqa: E402
from metrics import evaluate  # noqa: E402

DATA = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results" / "section2_part1"
METHODS = ["cosine", "mcs", "pcc"]
METHOD_NAMES = {"cosine": "Raw cosine", "mcs": "Mean-centered cosine", "pcc": "Pearson"}
BETAS = [5, 10, 20, 40]
KS = [5, 10, 20, 40]
K_TOP = 10
# validated categorical colours (first three slots of the reference palette)
COLORS = {"cosine": "#257de0", "mcs": "#f47230", "pcc": "#00b894"}
INK, GRID = "#191919", "#d9d9d9"


def load_data():
    d = {name: pd.read_csv(DATA / f"{name}.csv")
         for name in ["train_full", "train_fit", "val", "test", "target_users"]}
    return d


class Setting:
    """One experimental setting: a training matrix plus the evaluation pairs
    (the target users' held-out ratings).
      final setting      : train_full (80%) -> evaluate on test.csv
      validation setting : train_fit (64%)  -> evaluate on val.csv"""

    def __init__(self, name, train_df, eval_df, target_ids):
        self.name = name
        self.rm = RatingMatrix(train_df)
        self.target_ids = list(target_ids)
        self.t_row = {u: self.rm.u_index[u] for u in self.target_ids}
        ev = eval_df[eval_df.user_id.isin(self.target_ids)]
        ev = ev.sort_values(["user_id", "item_id"]).reset_index(drop=True)
        assert ev.user_id.isin(self.rm.u_index).all() and ev.item_id.isin(self.rm.i_index).all()
        self.ev = ev
        self.ev_u = ev.user_id.map(self.rm.u_index).to_numpy()
        self.ev_i = ev.item_id.map(self.rm.i_index).to_numpy()
        self.ev_r = ev.rating.to_numpy(float)
        self._sim = {}
        self.sim_seconds = {m: 0.0 for m in METHODS}

    def sim(self, method, u_row):
        """(similarity, n_common) of the target to every user; cached; timed."""
        key = (method, u_row)
        if key not in self._sim:
            t0 = time.perf_counter()
            self._sim[key] = similarity_to_all(self.rm, u_row, method)
            self.sim_seconds[method] += time.perf_counter() - t0
        return self._sim[key]

    def weighted(self, method, u_row, beta=None, mode="discount"):
        """Similarity used for neighbour selection.
        beta None      : raw similarity
        mode 'discount': DS = sim * min(n,beta)/beta           (assignment, Lecture 8)
        mode 'hard'    : supplementary variant, sim kept only if n >= beta, else undefined"""
        s, n = self.sim(method, u_row)
        if beta is None:
            return s, n
        if mode == "discount":
            return discount(s, n, beta), n
        w = s.copy()
        w[n < beta] = np.nan
        return w, n


def top_global(w, n, k=K_TOP):
    """Top-k users by similarity regardless of item: only POSITIVE, defined values.
    Returns (user rows, similarities, n_common)."""
    with np.errstate(invalid="ignore"):
        idx = np.flatnonzero(w > 0)
    order = np.lexsort((idx, -n[idx], -w[idx]))[:k]
    idx = idx[order]
    return idx, w[idx], n[idx]


def outside_top_r(w, n, labels, u_row, R):
    """O_R(u): the R users outside u's cluster with the largest positive DS.
    Ties follow the group rule: larger number of co-rated items n, then the
    smaller row index (deterministic)."""
    outside = np.flatnonzero((labels != labels[u_row]) & (w > 0))
    order = np.lexsort((outside, -n[outside], -w[outside]))[:R]
    return outside[order]


def item_neighbors(rm, w, n, i_col, kmax):
    """Neighbours for predicting item i: users who rated i with positive similarity,
    best first (at most kmax).  Returns (user rows, similarities, their ratings of i)."""
    lo, hi = rm.R_csc.indptr[i_col], rm.R_csc.indptr[i_col + 1]
    users = rm.R_csc.indices[lo:hi]
    ratings = rm.R_csc.data[lo:hi]
    s = w[users]
    with np.errstate(invalid="ignore"):
        ok = s > 0
    users, ratings, s = users[ok], ratings[ok], s[ok]
    order = np.lexsort((users, -n[users], -s))[:kmax]
    return users[order], s[order], ratings[order]


def predict_value(rm, method, u_row, users, s, ratings, k):
    """Prediction from the first k neighbours (arrays already sorted best-first)."""
    if len(users) == 0:
        return np.nan
    users, s, ratings = users[:k], s[:k], ratings[:k]
    if method == "cosine":
        return float((s * ratings).sum() / s.sum())
    return float(rm.mean[u_row] + (s * (ratings - rm.mean[users])).sum() / s.sum())


def run_config(setting, method, beta=None, mode="discount", ks=KS):
    """Predict every evaluation pair of the setting for one configuration.
    Returns dict: raw[k], n_used[k] (arrays over evaluation pairs; NaN = no
    prediction) and the wall-clock seconds spent in the prediction stage."""
    rm, N, kmax = setting.rm, len(setting.ev), max(ks)
    raw = {k: np.full(N, np.nan) for k in ks}
    n_used = {k: np.zeros(N, dtype=int) for k in ks}
    t0 = time.perf_counter()
    cache = {}
    for j in range(N):
        u = setting.ev_u[j]
        if u not in cache:
            cache[u] = setting.weighted(method, u, beta, mode)
        w, n = cache[u]
        users, s, ratings = item_neighbors(rm, w, n, setting.ev_i[j], kmax)
        for k in ks:
            raw[k][j] = predict_value(rm, method, u, users, s, ratings, k)
            n_used[k][j] = min(k, len(users))
    return {"raw": raw, "n_used": n_used, "pred_seconds": time.perf_counter() - t0}


def score(actual, raw_pred):
    """MAE/RMSE/coverage after clipping to [1,5] (NaN = no prediction stays NaN)."""
    with np.errstate(invalid="ignore"):
        clipped = int(np.sum((raw_pred < 1) | (raw_pred > 5)))
    m = evaluate(actual, np.clip(raw_pred, 1.0, 5.0))
    m["n_clipped"] = clipped
    return m


def style_axes(ax, title, xlabel, ylabel):
    """Common chart styling: thin recessive grid, text in ink colour, labelled axes."""
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK)
