"""
AIE425 Intelligent Recommender Systems - Fall Semester 26/27
Assignment 1 - Section 3, Part 3: Computational Complexity Challenge
Track A owner: Mohamed Waleed (ID 222101448) - Group 14

Question: K-means clustering cuts the NUMBER of user-user similarity
comparisons. How much of that saving shows up as real time and memory, what
does it cost in accuracy / coverage, and when is it not worth it?

Three systems are compared (spec 6.3 Part 3):
    global   : every user is a candidate neighbour
    strict   : only users in the target's own cluster (Track C, Section 3 Part 1)
    relaxed  : own cluster + the R most similar users outside it (Track B, Section 3 Part 2)

Inputs (read only, produced by other tracks)
    dataset/processed/train_full.csv, test.csv, target_users.csv      shared split, seed 425
    results/section2_part1/best_config.json         mcs, beta = 20, k = 40   (Track C)
    results/section3_part1/handoff_cluster_assignments_all_K.csv       K-means labels (Track C)
    results/section3_part1/cs31_selected_k.json     selected K = 15          (Track C)
    results/section3_part2/run_config.json          R values {5, 10, 20}     (Track B)
    section2_neighborhood_cf/user_based/{similarity,ubcf}.py           shared similarity + prediction
    section3_clustering_cf/kmeans/kmeans_core.py                        shared K-means (timing only)

Formulas
    m              number of users (6,040 training users, all clustered)
    m_c            number of users in cluster c
    C_global     = m (m - 1) / 2                     unique user pairs without clustering
    C_cluster    = sum_c m_c (m_c - 1) / 2           unique pairs inside clusters only
    Reduction(%) = (1 - C_cluster / C_global) * 100
    Factor       = C_global / C_cluster
    Memory       = number of stored similarity values * 8 bytes (64-bit float)
                   dense global matrix: m^2 * 8   |  dense cluster blocks: sum_c m_c^2 * 8
    Balanced     = the same K with sizes as equal as possible (floor/ceil of m/K)

Similarity is the group's final choice: mean-centred cosine (MCS) with
significance weighting DS = sim * min(n, beta) / beta  (beta = 20), k = 40.

Timings: wall-clock, median of REPEATS runs, one machine. They change between
machines and runs; comparison counts and memory sizes are exact.

Outputs -> results/section3_part3/
Run from the repo root (takes a few minutes):
    python section3_clustering_cf/complexity/part3_complexity.py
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
sys.path.insert(0, str(ROOT / "section2_neighborhood_cf" / "user_based"))
sys.path.insert(0, str(ROOT / "section3_clustering_cf" / "kmeans"))
sys.path.insert(0, str(ROOT / "utils"))
from ubcf import Setting, load_data, item_neighbors, predict_value, score  # noqa: E402
from similarity import CandidateBlock, similarity_to_all, discount  # noqa: E402
from kmeans_core import kmeans, user_features, zscore_fit, zscore_apply  # noqa: E402

OUT = ROOT / "results" / "section3_part3"
S2 = ROOT / "results" / "section2_part1"
S31 = ROOT / "results" / "section3_part1"
S32 = ROOT / "results" / "section3_part2"

REPEATS = 3            # every timing = median of 3 runs
BYTES = 8              # one 64-bit float
SEED = 425
BLUE, ORANGE, GREY, INK, GRID = "#257de0", "#f47230", "#9e9e9e", "#191919", "#e7e7e7"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pairs(n):
    """Number of unique pairs among n users: n(n-1)/2."""
    return n * (n - 1) // 2


def balanced_sizes(m, K):
    """K cluster sizes as equal as possible (sizes differ by at most 1)."""
    base, extra = divmod(m, K)
    return np.array([base + 1] * extra + [base] * (K - extra))


def timed(fn):
    """Run fn REPEATS times; return (median seconds, result of the last run)."""
    times, result = [], None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), result


def mb(n_values):
    return n_values * BYTES / 1024 ** 2


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=INK)


# ---------------------------------------------------------------------------
# Tasks 1-4, 7, 8: exact comparison counts, memory, cluster imbalance
# ---------------------------------------------------------------------------
def theory_table(m, labels_by_k):
    rows = []
    c_global = pairs(m)
    for K, lab in labels_by_k.items():
        sizes = np.bincount(lab, minlength=K)
        c_cluster = int(sum(pairs(int(s)) for s in sizes))
        bal = balanced_sizes(m, K)
        c_bal = int(sum(pairs(int(s)) for s in bal))
        rows.append(dict(
            K=K, m=m, min_size=int(sizes.min()), max_size=int(sizes.max()),
            mean_size=sizes.mean(), size_cv=sizes.std() / sizes.mean(),  # coefficient of variation
            largest_cluster_share_pct=100 * sizes.max() / m,
            C_global=c_global, C_cluster=c_cluster,
            reduction_pct=100 * (1 - c_cluster / c_global),
            reduction_factor=c_global / c_cluster,
            C_cluster_if_balanced=c_bal,
            imbalance_ratio=c_cluster / c_bal,                     # 1.0 = perfectly balanced
            extra_comparisons_from_imbalance=c_cluster - c_bal,
            # memory (64-bit floats)
            mem_global_dense_MiB=mb(m * m),
            mem_global_triangle_MiB=mb(c_global),
            mem_cluster_dense_MiB=mb(int((sizes.astype(np.int64) ** 2).sum())),
            mem_cluster_triangle_MiB=mb(c_cluster),
            mem_cluster_dense_if_balanced_MiB=mb(int((bal.astype(np.int64) ** 2).sum())),
        ))
    return pd.DataFrame(rows)


def extreme_partition_example(m, K):
    """Q3.11: same K, three different size patterns -> very different work."""
    one_giant = np.array([m - (K - 1)] + [1] * (K - 1))
    half_half = np.array([m // 2, m - m // 2 - (K - 2)] + [1] * (K - 2))
    rows = []
    for name, sizes in [("balanced", balanced_sizes(m, K)),
                        ("two large clusters + singletons", half_half),
                        ("one giant cluster + singletons", one_giant)]:
        c = int(sum(pairs(int(s)) for s in sizes))
        rows.append(dict(K=K, partition=name, max_size=int(sizes.max()), C_cluster=c,
                         reduction_pct=100 * (1 - c / pairs(m))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tasks 5, 6, 10: OFFLINE stage measured (fit K-means, build blocks,
# compute and store every within-candidate similarity)
# ---------------------------------------------------------------------------
def offline_global(rm, beta):
    """All-pairs similarity table without clustering: one row per user (m x m)."""
    m = len(rm.user_ids)
    S = np.empty((m, m))
    for u in range(m):
        s, n = similarity_to_all(rm, u, "mcs")
        S[u] = discount(s, n, beta)
    return S


def offline_clusters(rm, blocks, beta):
    """All-pairs similarity table inside each cluster (one m_c x m_c block per cluster)."""
    tables = {}
    for c, b in blocks.items():
        T = np.empty((len(b.rows), len(b.rows)))
        for a, u in enumerate(b.rows):
            s, n = similarity_to_all(rm, u, "mcs", block=b)
            T[a] = discount(s, n, beta)
        tables[c] = T
    return tables


def call_overhead(rm, n_users=300):
    """Time of one similarity call that scans only 2 candidates: almost all of
    it is fixed per-call work (extracting the target row, setting up arrays),
    which clustering cannot remove. Median over REPEATS, averaged per call."""
    tiny = CandidateBlock(rm, np.array([0, 1]))
    rows = np.arange(2, 2 + n_users)
    t, _ = timed(lambda: [similarity_to_all(rm, u, "mcs", block=tiny) for u in rows])
    return t / n_users


# ---------------------------------------------------------------------------
# Tasks 5, 9: ONLINE stage measured on the 30 target users' test ratings
# ---------------------------------------------------------------------------
def online_run(st, cand_blocks, beta, k):
    """cand_blocks: dict target_row -> CandidateBlock, or None for 'all users'.
    Similarity stage : target's similarity to its candidates (timed separately).
    Prediction stage : place them in a full-length array (NaN = not a candidate,
                       never 0) and predict every test pair (Lecture 6 MCS formula)."""
    rm, m = st.rm, len(st.rm.user_ids)
    targets = [st.t_row[u] for u in st.target_ids]

    def sim_stage():
        return {r: similarity_to_all(rm, r, "mcs", block=cand_blocks[r]) for r in targets}

    def pred_stage(S):
        W = {}
        for r in targets:
            s, n = S[r]
            b = cand_blocks[r]
            if b is None:
                W[r] = (discount(s, n, beta), n)
            else:
                w_full, n_full = np.full(m, np.nan), np.zeros(m)
                w_full[b.rows], n_full[b.rows] = discount(s, n, beta), n
                W[r] = (w_full, n_full)
        raw = np.full(len(st.ev), np.nan)
        for j in range(len(st.ev)):
            u = st.ev_u[j]
            w, n = W[u]
            users, sims, ratings = item_neighbors(rm, w, n, st.ev_i[j], k)
            raw[j] = predict_value(rm, "mcs", u, users, sims, ratings, k)
        return raw, W

    sim_t, S = timed(sim_stage)
    pred_t, (raw, W) = timed(lambda: pred_stage(S))
    comps = sum((m - 1) if cand_blocks[r] is None else (len(cand_blocks[r].rows) - 1)
                for r in targets)
    return dict(raw=raw, W=W, sim_seconds=sim_t, pred_seconds=pred_t, online_comparisons=comps)


def outside_top_r(w, labels, u_row, R):
    """Track B's rule: the R users OUTSIDE u's cluster with the largest positive DS
    (ties -> smaller row index)."""
    outside = np.flatnonzero((labels != labels[u_row]) & (w > 0))
    order = np.lexsort((outside, -w[outside]))[:R]
    return outside[order]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_reduction(off, path):
    fig, ax = plt.subplots(figsize=(7, 4.3), dpi=150)
    ax.plot(off.K, off.reduction_pct, color=BLUE, lw=2, marker="o", ms=8,
            mec="white", mew=2, label="comparison-count reduction (theory)")
    ax.plot(off.K, off.measured_time_reduction_pct, color=ORANGE, lw=2, marker="o", ms=8,
            mec="white", mew=2, label="similarity-stage time reduction (measured)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax, "Offline all-pairs similarity: theoretical vs measured saving",
          "Number of clusters K", "Reduction vs global (%)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_k_effects(online_k, global_row, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)
    ax[0].plot(online_k.K, online_k.online_comparisons, color=ORANGE, lw=2, marker="o", ms=8,
               mec="white", mew=2, label="strict clustering")
    ax[0].axhline(global_row.online_comparisons, color=BLUE, lw=2, label="global")
    ax[0].set_yscale("log")
    style(ax[0], "Online comparisons (30 targets)", "K", "similarity comparisons (log)")
    ax[1].plot(online_k.K, online_k.rmse_common, color=ORANGE, lw=2, marker="o", ms=8,
               mec="white", mew=2, label="strict clustering")
    ax[1].axhline(global_row.rmse_common, color=BLUE, lw=2, label="global")
    style(ax[1], "RMSE on pairs every method predicts", "K", "RMSE")
    ax[2].plot(online_k.K, online_k.coverage_pct, color=ORANGE, lw=2, marker="o", ms=8,
               mec="white", mew=2, label="strict clustering")
    ax[2].axhline(global_row.coverage_pct, color=BLUE, lw=2, label="global")
    style(ax[2], "Prediction coverage", "K", "coverage (%)")
    for a in ax:
        a.legend(frameon=False, fontsize=8)
    fig.suptitle("Effect of K: fewer comparisons, higher error, lower coverage (test set)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_imbalance(th, path):
    x = np.arange(len(th))
    fig, ax = plt.subplots(figsize=(7.5, 4.3), dpi=150)
    ax.bar(x - 0.2, th.C_cluster_if_balanced / 1e6, width=0.38, color=BLUE, label="if clusters were balanced")
    ax.bar(x + 0.2, th.C_cluster / 1e6, width=0.38, color=ORANGE, label="actual K-means clusters")
    for xi, r in zip(x, th.imbalance_ratio):
        ax.text(xi + 0.2, th.C_cluster.iloc[xi] / 1e6, f"x{r:.2f}", ha="center", va="bottom",
                fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(th.K)
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Cluster imbalance adds comparisons (labels: actual / balanced)",
          "Number of clusters K", "Within-cluster pairs (millions)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    best = json.load(open(S2 / "best_config.json"))
    sel = json.load(open(S31 / "cs31_selected_k.json"))
    tb = json.load(open(S32 / "run_config.json"))
    BETA, KNN, K_SEL = best["final_best_beta"], best["final_best_k"], sel["k_selected"]
    K_LIST, R_VALUES = sel["k_list"], tb["R_values"]
    assert best["final_best_method"] == "mcs"
    print(f"Config: mcs, beta={BETA}, k={KNN}, selected K={K_SEL}, K list={K_LIST}, R={R_VALUES}")

    d = load_data()
    st = Setting("final", d["train_full"], d["test"], d["target_users"].user_id)
    rm, m = st.rm, len(st.rm.user_ids)
    wide = pd.read_csv(S31 / "handoff_cluster_assignments_all_K.csv")
    assert (wide.user_id.to_numpy() == rm.user_ids).all(), "cluster file not aligned with matrix rows"
    labels_by_k = {K: wide[f"cluster_K{K}"].to_numpy() for K in K_LIST}

    # ---------------- Tasks 1-4, 7, 8 (exact) --------------------------------
    th = theory_table(m, labels_by_k)
    th.to_csv(OUT / "T1_4_7_8_comparisons_memory_imbalance.csv", index=False)
    ext = extreme_partition_example(m, K_SEL)
    ext.to_csv(OUT / "Q3_11_same_K_different_partitions.csv", index=False)
    print("\nTheory:\n", th[["K", "C_global", "C_cluster", "reduction_pct", "reduction_factor",
                             "imbalance_ratio", "mem_global_dense_MiB", "mem_cluster_dense_MiB"]].round(3).to_string(index=False))

    # ---------------- OFFLINE stage (measured) -------------------------------
    print("\nOffline: global all-pairs similarity table ...", flush=True)
    t_glob, S_glob = timed(lambda: offline_global(rm, BETA))
    glob_bytes = S_glob.nbytes
    overhead = call_overhead(rm)

    # K-means re-run here only to TIME it on this machine (labels must equal Track C's)
    X = user_features(rm)
    mu, sigma = zscore_fit(X)
    Z = zscore_apply(X, mu, sigma)

    off_rows = [dict(K=0, system="global", kmeans_seconds=0.0, block_build_seconds=0.0,
                     similarity_seconds=t_glob, similarity_calls=m,
                     pairs_evaluated=m * (m - 1), stored_MiB=glob_bytes / 1024 ** 2)]
    for K in K_LIST:
        lab = labels_by_k[K]
        t_km, km = timed(lambda: kmeans(Z, K, seed=SEED, n_init=10))
        assert np.array_equal(km["labels"], lab), f"K-means labels differ from Track C for K={K}"
        t_blk, blocks = timed(lambda: {c: CandidateBlock(rm, np.flatnonzero(lab == c)) for c in range(K)})
        print(f"  K={K}: clustered all-pairs table ...", flush=True)
        t_sim, tables = timed(lambda: offline_clusters(rm, blocks, BETA))
        # check: a similarity inside a cluster equals the same pair in the global table
        b0 = blocks[int(np.argmax(np.bincount(lab)))]
        assert np.allclose(tables[int(np.argmax(np.bincount(lab)))], S_glob[np.ix_(b0.rows, b0.rows)], equal_nan=True)
        sizes = np.bincount(lab, minlength=K)
        off_rows.append(dict(K=K, system="strict clusters", kmeans_seconds=t_km, block_build_seconds=t_blk,
                             similarity_seconds=t_sim, similarity_calls=m,
                             pairs_evaluated=int((sizes * (sizes - 1)).sum()),
                             stored_MiB=sum(T.nbytes for T in tables.values()) / 1024 ** 2))
        del tables
    del S_glob
    off = pd.DataFrame(off_rows)
    g = off.iloc[0]
    off["theoretical_factor"] = g.pairs_evaluated / off.pairs_evaluated
    off["measured_speedup_similarity"] = g.similarity_seconds / off.similarity_seconds
    off["total_offline_seconds"] = off.kmeans_seconds + off.block_build_seconds + off.similarity_seconds
    off["measured_speedup_total"] = g.similarity_seconds / off.total_offline_seconds
    off["fixed_overhead_seconds_est"] = overhead * off.similarity_calls     # cannot be removed by clustering
    off.to_csv(OUT / "T5_6_10_offline_measured.csv", index=False)
    off_k = off[off.system != "global"].merge(th[["K", "reduction_pct"]], on="K")
    off_k["measured_time_reduction_pct"] = 100 * (1 - off_k.similarity_seconds / g.similarity_seconds)

    # ---------------- ONLINE stage (measured, 30 targets) ---------------------
    targets = [st.t_row[u] for u in st.target_ids]
    print("\nOnline: global ...", flush=True)
    on_global = online_run(st, {r: None for r in targets}, BETA, KNN)
    G = on_global["W"]                       # global DS of each target (also used to find outsiders)
    runs = {("global", 0, 0): on_global}
    for K in K_LIST:
        lab = labels_by_k[K]
        blocks = {c: CandidateBlock(rm, np.flatnonzero(lab == c)) for c in range(K)}
        runs[("strict", K, 0)] = online_run(st, {r: blocks[lab[r]] for r in targets}, BETA, KNN)
        if K == K_SEL:
            for R in R_VALUES:
                cand = {r: CandidateBlock(rm, np.concatenate([np.flatnonzero(lab == lab[r]),
                                                              outside_top_r(G[r][0], lab, r, R)]))
                        for r in targets}
                runs[("relaxed", K, R)] = online_run(st, cand, BETA, KNN)
        print(f"  K={K} done", flush=True)

    every = np.column_stack([~np.isnan(v["raw"]) for v in runs.values()]).all(axis=1)
    on_rows = []
    for (system, K, R), v in runs.items():
        full, common = score(st.ev_r, v["raw"]), score(st.ev_r[every], v["raw"][every])
        on_rows.append(dict(system=system, K=K, R=R, n_requested=full["n_requested"],
                            n_predicted=full["n_predicted"], coverage_pct=full["coverage_pct"],
                            mae=full["mae"], rmse=full["rmse"], n_common_pairs=int(every.sum()),
                            mae_common=common["mae"], rmse_common=common["rmse"],
                            online_comparisons=v["online_comparisons"],
                            sim_seconds=v["sim_seconds"], pred_seconds=v["pred_seconds"],
                            total_online_seconds=v["sim_seconds"] + v["pred_seconds"]))
    on = pd.DataFrame(on_rows)
    gl = on.iloc[0]
    on["comparison_reduction_pct"] = 100 * (1 - on.online_comparisons / gl.online_comparisons)
    on["sim_time_reduction_pct"] = 100 * (1 - on.sim_seconds / gl.sim_seconds)
    on["total_time_reduction_pct"] = 100 * (1 - on.total_online_seconds / gl.total_online_seconds)
    on.to_csv(OUT / "T5_6_9_online_measured.csv", index=False)

    # consistency checks with the other tracks (same numbers, same code)
    tcp = pd.read_csv(S31 / "handoff_predictions_clustered_vs_global_test.csv")
    checks = {}
    for K in K_LIST:
        t = tcp[tcp.K == K].sort_values(["user_id", "item_id"])
        checks[f"strict_K{K}_equals_trackC"] = bool(np.allclose(t.pred_cluster_raw, runs[("strict", K, 0)]["raw"], equal_nan=True))
    checks["global_equals_trackC"] = bool(np.allclose(t.pred_global_raw, on_global["raw"], equal_nan=True))
    m9 = pd.read_csv(S32 / "M9_strict_vs_relaxed_vs_global.csv").set_index("variant")
    for R in R_VALUES:
        row = on[(on.system == "relaxed") & (on.R == R)].iloc[0]
        checks[f"relaxed_R{R}_mae_equals_trackB"] = bool(np.isclose(row.mae, m9.loc[f"relaxed_R{R}", "mae"]))
    print("\nConsistency checks:", checks)

    # ---------------- Q3.12: when does clustering pay for itself? ------------
    sel_off = off[off.K == K_SEL].iloc[0]
    sel_on = on[(on.system == "strict") & (on.K == K_SEL)].iloc[0]
    saved_per_target = (gl.sim_seconds - sel_on.sim_seconds) / len(targets)
    setup = sel_off.kmeans_seconds + sel_off.block_build_seconds
    q312 = dict(K=K_SEL, clustering_setup_seconds=float(setup),
                online_similarity_saving_per_target_seconds=float(saved_per_target),
                break_even_target_requests=float(setup / saved_per_target) if saved_per_target > 0 else None,
                offline_global_table_seconds=float(g.similarity_seconds),
                offline_cluster_table_plus_setup_seconds=float(sel_off.total_offline_seconds),
                per_call_overhead_ms=float(overhead * 1000))

    # ---------------- Final comparison table (spec Part 3 + Part 4 input) ----
    final = []
    sel_th = th[th.K == K_SEL].iloc[0]
    for name, key in [("global user CF", ("global", 0, 0)), (f"strict clusters K={K_SEL}", ("strict", K_SEL, 0))] + \
                     [(f"relaxed K={K_SEL}, R={R}", ("relaxed", K_SEL, R)) for R in R_VALUES]:
        r = on[(on.system == key[0]) & (on.K == key[1]) & (on.R == key[2])].iloc[0]
        # offline work and memory per system:
        #   global  : full m x m table
        #   strict  : K-means + cluster blocks + within-cluster tables
        #   relaxed : strict + every user's similarity to ALL users (to find its R best
        #             outsiders, Track B) + a stored list of R (similarity, user id) per user
        if key[0] == "global":
            off_pairs, off_s, mem = sel_th.C_global, g.similarity_seconds, sel_th.mem_global_dense_MiB
        elif key[0] == "strict":
            off_pairs, off_s, mem = sel_th.C_cluster, sel_off.total_offline_seconds, sel_th.mem_cluster_dense_MiB
        else:
            off_pairs = sel_th.C_global
            off_s = sel_off.total_offline_seconds + g.similarity_seconds
            mem = sel_th.mem_cluster_dense_MiB + mb(2 * m * key[2])
        final.append(dict(system=name, mae=r.mae, rmse=r.rmse, coverage_pct=r.coverage_pct,
                          offline_unique_pairs=int(off_pairs),
                          online_comparisons_30_targets=int(r.online_comparisons),
                          online_seconds_30_targets=r.total_online_seconds,
                          offline_seconds=off_s, memory_MiB=mem,
                          offline_basis=("estimated global + clustered stages, excludes outsider extraction"
                                         if key[0] == "relaxed" else "measured stage medians")))
    final = pd.DataFrame(final)
    final.to_csv(OUT / "R8_final_complexity_comparison.csv", index=False)

    # ---------------- Figures -------------------------------------------------
    plot_reduction(off_k, OUT / "F1_theory_vs_measured_reduction.png")
    plot_k_effects(on[on.system == "strict"], gl, OUT / "F2_effect_of_K_online.png")
    plot_imbalance(th, OUT / "F3_cluster_imbalance.png")

    summary = dict(config=dict(method="mcs", beta=BETA, k=KNN, K_selected=K_SEL, R_values=R_VALUES,
                               repeats=REPEATS, m_users=m, n_targets=len(targets), n_test_pairs=len(st.ev)),
                   consistency_checks=checks, Q3_12_break_even=q312,
                   global_dense_matrix_bytes_measured=int(glob_bytes))
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2, default=float)

    pd.set_option("display.width", 220)
    print("\nOffline (measured):\n", off.round(3).to_string(index=False))
    print("\nOnline (measured):\n", on[["system", "K", "R", "coverage_pct", "mae", "rmse", "rmse_common",
                                        "online_comparisons", "comparison_reduction_pct", "sim_seconds",
                                        "pred_seconds", "total_time_reduction_pct"]].round(4).to_string(index=False))
    print("\nQ3.11:\n", ext.round(2).to_string(index=False))
    print("\nQ3.12:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in q312.items()})
    print("\nFinal:\n", final.round(4).to_string(index=False))
    print(f"\nAll outputs in {OUT}")


if __name__ == "__main__":
    main()
