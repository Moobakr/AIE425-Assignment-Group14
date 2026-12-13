"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 3 Part 1: clustering core (all written by hand with NumPy)
Author: kareem osama (222101196)

Contents
  user_features   X_u = [mean rating, log(1 + n_u), std of ratings]   (training ratings only)
  zscore_fit / zscore_apply   z = (x - mu) / sigma   (mu, sigma = POPULATION mean / std, 1/N)
  kmeans          Lloyd's algorithm (Lecture 10): initialise K centroids, assign to the nearest
                  centroid (Euclidean), recompute centroids, repeat until no label changes;
                  several random restarts, keep the lowest WCSS
  wcss            J = sum_j sum_{x in C_j} ||x - mu_j||^2
  silhouette      s(i) = (b(i) - a(i)) / max(a(i), b(i)) computed EXACTLY on all users
Conventions: natural log; std uses 1/N (population); a cluster with a single user has s = 0.
Empty clusters (rare) are re-seeded with the point farthest from its centroid.
"""
import numpy as np


def user_features(rm):
    """Feature matrix (n_users x 3) from a RatingMatrix built on TRAINING ratings only.
    columns: mean rating, log(1 + number of ratings), population std of the user's ratings."""
    n = rm.n_ratings.astype(float)
    mean = rm.mean
    mean_sq = np.asarray(rm.R2.sum(axis=1)).ravel() / n          # E[r^2]
    var = np.maximum(mean_sq - mean ** 2, 0.0)                    # population variance
    return np.column_stack([mean, np.log1p(n), np.sqrt(var)])


def zscore_fit(X):
    """Per-column mean and population std. Fitted on training users only."""
    mu = X.mean(axis=0)
    sigma = np.sqrt(((X - mu) ** 2).mean(axis=0))                 # sqrt( (1/N) sum (x - mu)^2 )
    if np.any(sigma == 0):
        raise ValueError("a feature has zero variance; cannot Z-score it")
    return mu, sigma


def zscore_apply(X, mu, sigma):
    return (X - mu) / sigma


def _sq_dist(X, C):
    """Squared Euclidean distance between every row of X and every row of C (N x K)."""
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def wcss(X, labels, centroids):
    return float(((X - centroids[labels]) ** 2).sum())


def kmeans(X, K, seed=425, n_init=10, max_iter=300, init=None):
    """K-means (Lloyd). Returns dict(labels, centroids, wcss, n_iter, converged, restarts_wcss).
    init: optional (K x d) array of starting centroids (used to reproduce lecture examples);
          otherwise each restart picks K distinct users at random (rng seeded with `seed`).
    Ties in the nearest-centroid test go to the lowest centroid index."""
    rng = np.random.default_rng(seed)
    best, restarts = None, []
    for r in range(1 if init is not None else n_init):
        C = np.array(init, dtype=float) if init is not None else X[rng.choice(len(X), K, replace=False)].copy()
        labels = None
        converged = False
        for it in range(1, max_iter + 1):
            d2 = _sq_dist(X, C)
            new = d2.argmin(axis=1)
            if labels is not None and np.array_equal(new, labels):
                converged = True
                break
            labels = new
            for j in range(K):
                members = X[labels == j]
                if len(members) == 0:                              # empty cluster: re-seed
                    far = d2[np.arange(len(X)), labels].argmax()
                    C[j] = X[far]
                    labels[far] = j
                else:
                    C[j] = members.mean(axis=0)
        total = wcss(X, labels, C)
        restarts.append(total)
        if best is None or total < best["wcss"]:
            best = dict(labels=labels.copy(), centroids=C.copy(), wcss=total, n_iter=it, converged=converged)
    best["restarts_wcss"] = restarts
    return best


def silhouette_all(X, labels_by_k, chunk=400):
    """Exact silhouette for several clusterings at once.
    labels_by_k: dict K -> label array. Returns dict K -> (mean silhouette, per-point silhouette).
    Distances are computed in chunks of rows (no N x N matrix is stored) and reused for every K."""
    N = len(X)
    sq = (X ** 2).sum(axis=1)
    onehot, sizes = {}, {}
    for K, lab in labels_by_k.items():
        oh = np.zeros((N, lab.max() + 1))
        oh[np.arange(N), lab] = 1.0
        onehot[K], sizes[K] = oh, oh.sum(axis=0)
    s = {K: np.zeros(N) for K in labels_by_k}
    for start in range(0, N, chunk):
        idx = np.arange(start, min(N, start + chunk))
        D = np.sqrt(np.maximum(sq[idx, None] + sq[None, :] - 2 * X[idx] @ X.T, 0.0))   # chunk x N
        for K, lab in labels_by_k.items():
            sums = D @ onehot[K]                                   # sum of distances to each cluster
            own = lab[idx]
            n_own = sizes[K][own]
            a = sums[np.arange(len(idx)), own] / np.maximum(n_own - 1, 1)   # self-distance is 0
            other = sums / sizes[K][None, :]
            other[np.arange(len(idx)), own] = np.inf
            b = other.min(axis=1) if other.shape[1] > 1 else np.zeros(len(idx))
            with np.errstate(invalid="ignore", divide="ignore"):
                val = (b - a) / np.maximum(a, b)
            val[n_own <= 1] = 0.0                                  # singleton cluster
            val[np.isnan(val)] = 0.0
            s[K][idx] = val
    return {K: (float(s[K].mean()), s[K]) for K in labels_by_k}


def elbow_k(ks, wcss_values):
    """Elbow by the 'largest distance to the chord' rule: normalise K and WCSS to [0,1],
    draw the line from the first to the last point, return the K whose point is farthest below it."""
    x = (np.array(ks, float) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(wcss_values, float) - min(wcss_values)) / (max(wcss_values) - min(wcss_values))
    chord = y[0] + (y[-1] - y[0]) * x
    return int(ks[int(np.argmax(chord - y))])
