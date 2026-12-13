"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 3 Part 1 (step 1): cluster the users with K-means
Author: kareem osama (222101196)

Features (training ratings only = train_full.csv): mean rating, log(1+n_u), std of ratings,
Z-scored with population mean/std.  K in {5,10,15,20,30,50}; for each K: WCSS, mean silhouette
(EXACT, all users), cluster sizes.  Selection rule (fixed BEFORE looking at results):
  1. elbow K   = K farthest from the chord of the normalised WCSS curve
  2. silhouette K = K with the highest mean silhouette
  3. if they agree choose it; otherwise choose the K with the highest silhouette among K >= elbow K
Outputs -> results/section3_part1/
Run: python section3_clustering_cf/kmeans/cs31_run_kmeans.py
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "section2_neighborhood_cf" / "user_based"))
from kmeans_core import (elbow_k, kmeans, silhouette_all, user_features, zscore_apply, zscore_fit)  # noqa: E402
from ubcf import load_data, style_axes, INK  # noqa: E402
from similarity import RatingMatrix  # noqa: E402

SEED = 425
K_LIST = [5, 10, 15, 20, 30, 50]
OUT = ROOT / "results" / "section3_part1"
FEATURES = ["mean_rating", "log1p_n_ratings", "std_rating"]
BLUE, ORANGE = "#257de0", "#f47230"


def describe(z_centroid):
    """Plain-language label from the Z-scored centroid (threshold 0.5 sd)."""
    m, n, s = z_centroid
    parts = [("generous" if m > .5 else "harsh" if m < -.5 else "average-rating"),
             ("heavy raters" if n > .5 else "light raters" if n < -.5 else "medium-activity"),
             ("high-spread" if s > .5 else "low-spread" if s < -.5 else "mid-spread")]
    return ", ".join(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_data()
    rm = RatingMatrix(d["train_full"])
    X = user_features(rm)
    mu, sigma = zscore_fit(X)
    Z = zscore_apply(X, mu, sigma)
    pd.DataFrame({"feature": FEATURES, "mean": mu, "std_population": sigma}).to_csv(OUT / "cs31_zscore_params.csv", index=False)
    print(f"users clustered: {len(Z)} (all users with training ratings); features {FEATURES}")

    res, labels_by_k, rt = {}, {}, {}
    for K in K_LIST:
        t0 = time.perf_counter()
        res[K] = kmeans(Z, K, seed=SEED, n_init=10)
        rt[K] = time.perf_counter() - t0
        labels_by_k[K] = res[K]["labels"]
        print(f"  K={K:2d} WCSS={res[K]['wcss']:.1f} iters={res[K]['n_iter']} converged={res[K]['converged']} "
              f"restart WCSS range {min(res[K]['restarts_wcss']):.1f}-{max(res[K]['restarts_wcss']):.1f}")
    sil = silhouette_all(Z, labels_by_k)

    rows = []
    for K in K_LIST:
        sz = np.bincount(labels_by_k[K], minlength=K)
        rows.append(dict(K=K, wcss=res[K]["wcss"], silhouette=sil[K][0], min_size=int(sz.min()),
                         median_size=float(np.median(sz)), max_size=int(sz.max()),
                         n_small_lt30=int((sz < 30).sum()), kmeans_seconds=rt[K], iterations=res[K]["n_iter"]))
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "cs31_kmeans_metrics.csv", index=False)
    print(met.round(4).to_string(index=False))

    k_elbow = elbow_k(K_LIST, met.wcss.tolist())
    k_sil = int(met.loc[met.silhouette.idxmax(), "K"])
    if k_elbow == k_sil:
        k_sel, rule = k_sil, "elbow and silhouette agree"
    else:
        cand = met[met.K >= k_elbow]
        k_sel = int(cand.loc[cand.silhouette.idxmax(), "K"])
        rule = f"disagree (elbow {k_elbow}, silhouette {k_sil}); highest silhouette among K >= elbow K"
    print(f"elbow K = {k_elbow}; best-silhouette K = {k_sil}; selected K = {k_sel} ({rule})")
    json.dump(dict(k_elbow=k_elbow, k_silhouette=k_sil, k_selected=k_sel, rule=rule, seed=SEED, k_list=K_LIST),
              open(OUT / "cs31_selected_k.json", "w"), indent=2)

    # ---- cluster sizes (long) and assignments ----
    size_rows = [dict(K=K, cluster=c, size=int(n)) for K in K_LIST for c, n in enumerate(np.bincount(labels_by_k[K], minlength=K))]
    pd.DataFrame(size_rows).to_csv(OUT / "cs31_cluster_sizes.csv", index=False)
    wide = pd.DataFrame({"user_id": rm.user_ids})
    for K in K_LIST:
        wide[f"cluster_K{K}"] = labels_by_k[K]
    wide.to_csv(OUT / "handoff_cluster_assignments_all_K.csv", index=False)
    wide[["user_id", f"cluster_K{k_sel}"]].rename(columns={f"cluster_K{k_sel}": "cluster"}).to_csv(
        OUT / "handoff_cluster_assignments_selectedK.csv", index=False)
    np.save(OUT / "cs31_silhouette_per_user_selectedK.npy", sil[k_sel][1])

    # ---- profiles of the selected clustering ----
    lab = labels_by_k[k_sel]
    prof = []
    for c in range(k_sel):
        m = lab == c
        prof.append(dict(cluster=c, size=int(m.sum()), mean_rating=X[m, 0].mean(), median_n_ratings=float(np.median(np.expm1(X[m, 1]))),
                         std_rating=X[m, 2].mean(), z_mean=res[k_sel]["centroids"][c, 0], z_logn=res[k_sel]["centroids"][c, 1],
                         z_std=res[k_sel]["centroids"][c, 2], mean_silhouette=sil[k_sel][1][m].mean(),
                         description=describe(res[k_sel]["centroids"][c])))
    prof = pd.DataFrame(prof)
    prof.to_csv(OUT / "cs31_cluster_profiles_selectedK.csv", index=False)
    print(prof.round(3).to_string(index=False))

    tgt = d["target_users"].copy()
    tgt["cluster"] = [int(lab[rm.u_index[u]]) for u in tgt.user_id]
    tgt["cluster_size"] = tgt.cluster.map(lambda c: int((lab == c).sum()))
    tgt.to_csv(OUT / "cs31_target_user_clusters_selectedK.csv", index=False)
    print(tgt[["user_id", "activity", "cluster", "cluster_size"]].to_string(index=False))

    # ---- figures ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(K_LIST, met.wcss, color=BLUE, marker="o", lw=2)
    ax[0].axvline(k_elbow, color=INK, ls="--", lw=1); ax[0].text(k_elbow + .5, met.wcss.max() * .95, f"elbow K={k_elbow}", color=INK, fontsize=9)
    style_axes(ax[0], "Elbow: WCSS vs K", "K (clusters)", "WCSS")
    ax[1].plot(K_LIST, met.silhouette, color=ORANGE, marker="o", lw=2)
    ax[1].axvline(k_sel, color=INK, ls="--", lw=1); ax[1].text(k_sel + .5, met.silhouette.min(), f"selected K={k_sel}", color=INK, fontsize=9)
    style_axes(ax[1], "Mean silhouette vs K", "K (clusters)", "mean silhouette")
    fig.tight_layout(); fig.savefig(OUT / "cs31_fig_elbow_silhouette.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    sz = np.sort(np.bincount(lab, minlength=k_sel))[::-1]
    ax.bar(range(k_sel), sz, color=BLUE)
    style_axes(ax, f"Cluster sizes, K={k_sel} (sorted)", "cluster rank", "users")
    fig.tight_layout(); fig.savefig(OUT / "cs31_fig_cluster_sizes.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
