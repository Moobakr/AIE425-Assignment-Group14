"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 3 Part 1 (step 2): clustered CF vs global CF  + evidence for Q3.1-Q3.4
Author: kareem osama (222101196)

Clustered CF: for a target user u in cluster c, the candidate neighbours are ONLY the other users of
cluster c.  Everything else is identical to global CF (same data: train_full -> test.csv, mean-centered
cosine, discount beta=20, neighbourhood size k=40, per-item neighbours, positive similarity, clip [1,5]).
Run cs31_run_kmeans.py first.  Outputs -> results/section3_part1/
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
from ubcf import (Setting, load_data, item_neighbors, predict_value, run_config, score, top_global, style_axes, INK)  # noqa: E402
from similarity import CandidateBlock, discount, similarity_to_all  # noqa: E402

OUT = ROOT / "results" / "section3_part1"
METHOD = "mcs"
BLUE, ORANGE = "#257de0", "#f47230"
REPEATS = 3


def main():
    best = json.loads((ROOT / "results/section2_part1/best_config.json").read_text())
    selected = best["per_method"][METHOD]
    BETA, KNN = selected["beta"], selected["k"]
    d = load_data()
    st = Setting("final", d["train_full"], d["test"], d["target_users"].user_id)
    rm, N = st.rm, len(st.ev)
    wide = pd.read_csv(OUT / "handoff_cluster_assignments_all_K.csv")
    assert (wide.user_id.to_numpy() == rm.user_ids).all(), "cluster file not aligned with the rating matrix"
    sel = json.load(open(OUT / "cs31_selected_k.json"))
    ks_list, k_sel = sel["k_list"], sel["k_selected"]
    m = len(rm.user_ids)

    # ---------- global baseline ----------
    g = run_config(st, METHOD, BETA, "discount", ks=[KNN])
    g_raw = g["raw"][KNN]
    g_score = score(st.ev_r, g_raw)
    def time_global():
        t0 = time.perf_counter()
        for u in st.target_ids:
            similarity_to_all(rm, st.t_row[u], METHOD)
        return time.perf_counter() - t0
    g_sim_t = float(np.median([time_global() for _ in range(REPEATS)]))
    print(f"GLOBAL  MAE {g_score['mae']:.4f} RMSE {g_score['rmse']:.4f} coverage {g_score['coverage_pct']:.2f}%  similarity time {g_sim_t:.3f}s")

    rows, pred_rows, cluster_rows = [], [], []
    for K in ks_list:
        lab = wide[f"cluster_K{K}"].to_numpy()
        t0 = time.perf_counter()
        blocks = {c: CandidateBlock(rm, np.flatnonzero(lab == c)) for c in range(K)}
        offline_block_s = time.perf_counter() - t0

        raw = np.full(N, np.nan); n_used = np.zeros(N, int)
        comps_cluster = 0
        # similarities (timed, repeated) -> scattered into full-length arrays
        def sims_for_all():
            out = {}
            for u in st.target_ids:
                r = st.t_row[u]; b = blocks[lab[r]]
                out[u] = similarity_to_all(rm, r, METHOD, block=b)
            return out
        times = []
        for _ in range(REPEATS):
            t0 = time.perf_counter(); S = sims_for_all(); times.append(time.perf_counter() - t0)
        sim_t = float(np.median(times))
        W = {}
        for u in st.target_ids:
            r = st.t_row[u]; b = blocks[lab[r]]
            s, n = S[u]
            comps_cluster += len(b.rows) - 1
            full_s = np.full(m, np.nan); full_n = np.zeros(m)
            full_s[b.rows] = discount(s, n, BETA); full_n[b.rows] = n
            W[u] = (full_s, full_n)
        t0 = time.perf_counter()
        for j in range(N):
            u = st.ev_u[j]; uid = rm.user_ids[u]
            w, n = W[uid]
            users, s, ratings = item_neighbors(rm, w, n, st.ev_i[j], KNN)
            raw[j] = predict_value(rm, METHOD, u, users, s, ratings, KNN)
            n_used[j] = min(KNN, len(users))
        pred_t = time.perf_counter() - t0
        c_score = score(st.ev_r, raw)

        both = ~np.isnan(raw) & ~np.isnan(g_raw)
        c_common = score(st.ev_r[both], raw[both]); g_common = score(st.ev_r[both], g_raw[both])
        comps_global = len(st.target_ids) * (m - 1)
        sz = np.bincount(lab, minlength=K)
        rows.append(dict(
            K=K, n_pairs=N,
            cl_n_pred=c_score["n_predicted"], cl_coverage_pct=c_score["coverage_pct"], cl_mae=c_score["mae"], cl_rmse=c_score["rmse"],
            gl_n_pred=g_score["n_predicted"], gl_coverage_pct=g_score["coverage_pct"], gl_mae=g_score["mae"], gl_rmse=g_score["rmse"],
            n_common=int(both.sum()), cl_mae_common=c_common["mae"], cl_rmse_common=c_common["rmse"],
            gl_mae_common=g_common["mae"], gl_rmse_common=g_common["rmse"],
            sim_computations_cluster=comps_cluster, sim_computations_global=comps_global,
            theoretical_reduction_pct=100 * (1 - comps_cluster / comps_global),
            sim_seconds_cluster=sim_t, sim_seconds_global=g_sim_t, measured_speedup_sim=g_sim_t / sim_t,
            pred_seconds_cluster=pred_t, pred_seconds_global=g["pred_seconds"],
            offline_block_build_s=offline_block_s))
        for j in range(N):
            pred_rows.append((K, st.ev.user_id[j], st.ev.item_id[j], st.ev_r[j], g_raw[j], raw[j], n_used[j]))
        print(f"K={K:2d} cluster MAE {c_score['mae']:.4f} RMSE {c_score['rmse']:.4f} cov {c_score['coverage_pct']:.2f}% | "
              f"common RMSE cl {c_common['rmse']:.4f} gl {g_common['rmse']:.4f} | comps -{rows[-1]['theoretical_reduction_pct']:.1f}% "
              f"sim time {sim_t:.3f}s vs {g_sim_t:.3f}s")
        # per-cluster results (for selected K, Q3.4)
        if K == k_sel:
            ev_cl = lab[st.ev_u]
            sil = np.load(OUT / "cs31_silhouette_per_user_selectedK.npy")
            for c in range(K):
                msk = ev_cl == c
                if msk.sum() == 0:
                    continue
                sc = score(st.ev_r[msk], raw[msk]); sg = score(st.ev_r[msk], g_raw[msk])
                cluster_rows.append(dict(cluster=c, size=int(sz[c]), mean_silhouette=float(sil[lab == c].mean()), n_pairs=int(msk.sum()),
                                         cl_coverage_pct=sc["coverage_pct"], cl_mae=sc["mae"], cl_rmse=sc["rmse"],
                                         gl_coverage_pct=sg["coverage_pct"], gl_mae=sg["mae"], gl_rmse=sg["rmse"]))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "cs31_clustered_vs_global.csv", index=False)
    pd.DataFrame(pred_rows, columns=["K", "user_id", "item_id", "actual", "pred_global_raw", "pred_cluster_raw", "n_neighbors_used"]
                 ).to_csv(OUT / "handoff_predictions_clustered_vs_global_test.csv", index=False)
    pd.DataFrame(cluster_rows).to_csv(OUT / "cs31_per_cluster_results_selectedK.csv", index=False)

    # ---------- evidence ----------
    lab = wide[f"cluster_K{k_sel}"].to_numpy()
    ev_rows = []
    for u in st.target_ids:
        r = st.t_row[u]
        s_all, n_all = st.sim("mcs", r)                         # global MCS (cached)
        p_all, _ = st.sim("pcc", r)                             # global Pearson
        same = (lab == lab[r]); same[r] = False
        other = (lab != lab[r])
        okp = same & ~np.isnan(p_all); oks = same & ~np.isnan(s_all); oko = other & ~np.isnan(s_all)
        top40 = top_global(discount(s_all, n_all, BETA), n_all, KNN)[0]
        ev_rows.append(dict(user_id=u, cluster=int(lab[r]), activity=d["target_users"].set_index("user_id").activity[u],
                            n_same_cluster=int(same.sum()), n_pcc_defined_same=int(okp.sum()),
                            pct_negative_pcc_same=100 * float((p_all[okp] < 0).mean()) if okp.any() else np.nan,
                            mean_mcs_same=float(s_all[oks].mean()), mean_mcs_other=float(s_all[oko].mean()),
                            pct_same_cluster_mcs_above_0_5=100 * float((s_all[oks] > .5).mean()),
                            **{f"pct_global_top{KNN}_in_same_cluster": 100 * float(same[top40].mean())}))
    ev = pd.DataFrame(ev_rows); ev.to_csv(OUT / "cs31_evidence_same_cluster_similarity.csv", index=False)
    print("\nEvidence (selected K=%d), mean over 30 targets:" % k_sel)
    print(ev.drop(columns=["user_id", "cluster", "activity"]).mean().round(3).to_string())

    # example of a negative-Pearson pair inside one cluster
    best = None
    for u in st.target_ids:
        r = st.t_row[u]; p, n = st.sim("pcc", r)
        c = np.flatnonzero((lab == lab[r]) & (np.arange(m) != r) & (p < -0.5) & (n >= 10))
        if len(c):
            v = c[np.argmin(p[c])]
            if best is None or p[v] < best[2]:
                best = (u, int(rm.user_ids[v]), float(p[v]), int(n[v]), int(lab[r]))
    if best:
        json.dump(dict(target=best[0], other_user=best[1], pearson=best[2], n_common=best[3], cluster=best[4],
                       mean_target=float(rm.mean[rm.u_index[best[0]]]), mean_other=float(rm.mean[rm.u_index[best[1]]])),
                  open(OUT / "cs31_negative_pearson_example.json", "w"), indent=2)
        print("negative Pearson example in same cluster:", best)

    # ---------- figures ----------
    met = pd.read_csv(OUT / "cs31_kmeans_metrics.csv")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(res.K, res.cl_rmse_common, color=ORANGE, marker="o", lw=2, label="clustered CF")
    ax[0].axhline(res.gl_rmse_common.iloc[0], color=BLUE, lw=2, label="global CF")
    ax[0].plot([], [])
    style_axes(ax[0], "RMSE on common pairs (test)", "K", "RMSE"); ax[0].legend(frameon=False)
    ax[1].plot(res.K, res.cl_coverage_pct, color=ORANGE, marker="o", lw=2, label="clustered CF")
    ax[1].axhline(res.gl_coverage_pct.iloc[0], color=BLUE, lw=2, label="global CF")
    style_axes(ax[1], "Coverage (test)", "K", "coverage (%)"); ax[1].legend(frameon=False)
    ax[2].plot(met.K, met.silhouette, color=BLUE, marker="o", lw=2, label="silhouette (left axis)")
    style_axes(ax[2], "Silhouette vs clustered RMSE", "K", "mean silhouette")
    ax2 = ax[2].twinx(); ax2.plot(res.K, res.cl_rmse_common, color=ORANGE, marker="s", lw=2); ax2.set_ylabel("clustered RMSE (common pairs)", color=INK)
    ax2.spines["top"].set_visible(False)
    ax[2].text(0.30, 0.92, "blue: silhouette   orange: RMSE", transform=ax[2].transAxes, fontsize=8, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "cs31_fig_clustered_vs_global.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
