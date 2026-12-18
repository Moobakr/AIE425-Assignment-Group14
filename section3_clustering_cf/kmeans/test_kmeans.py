"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 3 Part 1
Author: kareem osama (222101196)

Verification of kmeans_core.py
  Test A  Lecture 10 K-means Example 2 (10 users, 2 features, start centroids (4,1) and (6,1)):
          clusters must be {1..5} and {6..10}, centroids (2.6, 3.8) and (7.6, 3.4).
  Test B  Lecture 10 K-means Example 1 (7 users, K=2, start users 1 and 4): clusters {1,2,3} then
          {1,2} / {3,4,5,6,7} with centroids (1.25,1.5) and (3.9,5.1).
  Test C  silhouette (vectorised, chunked) == plain Python double loop on 300 real users.
  Test D  features and Z-score: match a pandas computation; Z columns have mean 0, population std 1.
  Test E  K-means is deterministic for seed 425 and WCSS never increases with more restarts.
Run:  python section3_clustering_cf/kmeans/test_kmeans.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "section2_neighborhood_cf" / "user_based"))

from kmeans_core import kmeans, silhouette_all, user_features, zscore_apply, zscore_fit  # noqa: E402
from similarity import RatingMatrix  # noqa: E402


def test_lecture_examples():
    X2 = np.array([[1, 3], [2, 2], [2, 4], [4, 6], [4, 4], [6, 2], [7, 5], [8, 4], [9, 3], [8, 3]], float)
    r = kmeans(X2, 2, init=[[4, 1], [6, 1]])
    ok2 = (r["labels"].tolist() == [0] * 5 + [1] * 5 and np.allclose(r["centroids"], [[2.6, 3.8], [7.6, 3.4]]))
    X1 = np.array([[1, 1], [1.5, 2], [3, 4], [5, 7], [3.5, 5], [4.5, 5], [3.5, 4.5]], float)
    r1 = kmeans(X1, 2, init=[[1, 1], [5, 7]])
    ok1 = (r1["labels"].tolist() == [0, 0, 1, 1, 1, 1, 1] and np.allclose(r1["centroids"], [[1.25, 1.5], [3.9, 5.1]]))
    print(f"  Example 2: labels {list(r['labels'])}, centroids {np.round(r['centroids'], 2).tolist()}")
    print(f"  Example 1: labels {list(r1['labels'])}, centroids {np.round(r1['centroids'], 2).tolist()}")
    print("  Test A:", "PASS" if ok2 else "FAIL", "| Test B:", "PASS" if ok1 else "FAIL")
    return ok1 and ok2


def slow_silhouette(X, lab):
    N = len(X)
    out = []
    for i in range(N):
        d = [math.dist(X[i], X[j]) for j in range(N)]
        own = [d[j] for j in range(N) if lab[j] == lab[i] and j != i]
        if not own:
            out.append(0.0); continue
        a = sum(own) / len(own)
        b = min(sum(d[j] for j in range(N) if lab[j] == c) / sum(1 for j in range(N) if lab[j] == c)
                for c in set(lab) if c != lab[i])
        out.append((b - a) / max(a, b))
    return sum(out) / N


def test_real_data():
    train = pd.read_csv(ROOT / "dataset" / "processed" / "train_full.csv")
    rm = RatingMatrix(train)
    X = user_features(rm)
    g = train.groupby("user_id").rating
    ref = np.column_stack([g.mean(), np.log1p(g.size()), g.std(ddof=0)])
    okf = np.allclose(X, ref, atol=1e-12)
    mu, sg = zscore_fit(X); Z = zscore_apply(X, mu, sg)
    okz = np.allclose(Z.mean(axis=0), 0, atol=1e-9) and np.allclose(Z.std(axis=0), 1, atol=1e-9)
    print(f"  features equal pandas: {okf};  Z-score mean 0 / std 1: {okz}")
    sub = Z[np.random.default_rng(425).choice(len(Z), 300, replace=False)]
    labs = {5: kmeans(sub, 5)["labels"], 12: kmeans(sub, 12)["labels"]}
    fast = silhouette_all(sub, labs, chunk=64)
    diffs = [abs(fast[K][0] - slow_silhouette(sub, list(labs[K]))) for K in labs]
    oks = all(np.isfinite(diff) and diff < 1e-9 for diff in diffs)
    print(f"  silhouette fast vs slow, largest difference {max(diffs):.2e}")
    a, b = kmeans(Z, 10), kmeans(Z, 10)
    okd = np.array_equal(a["labels"], b["labels"]) and min(a["restarts_wcss"]) == a["wcss"]
    print(f"  deterministic for seed 425: {np.array_equal(a['labels'], b['labels'])}; best restart kept: {min(a['restarts_wcss']) == a['wcss']}")
    print("  Test C:", "PASS" if oks else "FAIL", "| Test D:", "PASS" if (okf and okz) else "FAIL", "| Test E:", "PASS" if okd else "FAIL")
    return okf and okz and oks and okd


if __name__ == "__main__":
    print("Tests A/B - Lecture 10 K-means examples")
    a = test_lecture_examples()
    print("Tests C/D/E - real data")
    b = test_real_data()
    if not (a and b):
        raise SystemExit("SOMETHING FAILED")
    print("ALL PASSED")
