"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track B - Section 3 Part 2: The Missing Neighbor Problem
Author: Mohamed AbuBakr Ali (222101295)

Question: when K-means restricts the neighbour search to the target user's own
cluster, how many of the user's best (global) neighbours are lost, does that
hurt predictions, and can a small "boundary relaxation" fix it?

Inputs (all produced by other tracks - read only)
-------------------------------------------------
dataset/processed/                       shared split (train_full -> test), 30 targets
results/section3_part1/handoff_cluster_assignments_all_K.csv   K-means labels (Track C)
results/section3_part1/cs31_selected_k.json                    selected K = 15 (Track C)
results/section2_part1/best_config.json                        mcs, beta = 20, k = 40 (Track C)
section2_neighborhood_cf/user_based/{similarity,ubcf}.py       Track C similarity + prediction
    -> reused, so global / strict numbers are IDENTICAL to Track C's.

Definitions
-----------
sim(u,v)  = mean-centred cosine on co-rated items, user means over full training history
DS(u,v)   = sim(u,v) * min(n_uv, beta) / beta                   (significance weighting)
N10(u)    = global top-10 neighbours: the 10 users with the largest POSITIVE DS(u,v)
            among ALL users (item-independent ranking).
C(u)      = users in u's cluster, excluding u.
NP@10(u)  = |N10(u) ∩ C(u)| / 10

Prediction (Track C, Lecture 6):
    pred(u,i) = mean_u + Σ_v DS(u,v)(r_vi - mean_v) / Σ_v DS(u,v)
    over the k = 40 candidates with the largest positive DS who rated item i.
    No such candidate -> no prediction (NaN, lowers coverage). Clipped to [1,5].

Candidate sets compared
-----------------------
global        : all other users
strict        : C(u)
relaxed (R)   : C(u)  ∪  O_R(u),  where O_R(u) = the R users OUTSIDE u's cluster
                with the largest positive DS(u,v)   (Option A, R in {5, 10, 20})

Cost accounting for the relaxed variant: finding O_R(u) needs u's similarity to
every user. We treat that as an OFFLINE step (computed once and stored as a short
list of R ids); the ONLINE neighbour search then only scans |C(u)| + R users.
Both counts are reported separately.

Outputs -> results/section3_part2/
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
sys.path.insert(0, str(ROOT / "utils"))
from ubcf import Setting, load_data, item_neighbors, predict_value, top_global, score  # noqa: E402
from metrics import pearson
from similarity import CandidateBlock, similarity_to_all, discount  # noqa: E402

OUT = ROOT / "results" / "section3_part2"
S2 = ROOT / "results" / "section2_part1"
S31 = ROOT / "results" / "section3_part1"

R_VALUES = [5, 10, 20]      # number of outside neighbours allowed back in
TOP = 10                    # NP@10
REPEATS = 3                 # timings: median of 3 runs
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9e9e9e", "#333333"


# ----------------------------------------------------------------------------
# Configuration taken from the other tracks
# ----------------------------------------------------------------------------
def load_config():
    best = json.load(open(S2 / "best_config.json"))
    sel = json.load(open(S31 / "cs31_selected_k.json"))
    return {"method": best["final_best_method"], "beta": best["final_best_beta"],
            "k": best["final_best_k"], "K": sel["k_selected"], "K_list": sel["k_list"]}


# ----------------------------------------------------------------------------
# Core pieces
# ----------------------------------------------------------------------------
def neighbor_preservation(top_rows, labels, u_row):
    """NP@10 = |N10(u) ∩ C(u)| / 10.  Returns (NP, boolean array 'in same cluster')."""
    same = labels[top_rows] == labels[u_row]
    return same.sum() / TOP, same


def outside_top_r(w, n, labels, u_row, R):
    """O_R(u): the R users outside u's cluster with the largest positive DS.
    Ties follow the group rule: larger number of co-rated items n, then the
    smaller row index (deterministic)."""
    outside = np.flatnonzero((labels != labels[u_row]) & (w > 0))
    order = np.lexsort((outside, -n[outside], -w[outside]))[:R]
    return outside[order]


def restrict(w, allowed_rows):
    """Keep similarities only for the allowed candidates; all others become
    NaN (= 'not a candidate'), never 0."""
    out = np.full(len(w), np.nan)
    out[allowed_rows] = w[allowed_rows]
    return out


def predict_all(st, W, k):
    """Predict every test pair of the 30 targets using candidate similarities W[u_row]."""
    raw = np.full(len(st.ev), np.nan)
    n_used = np.zeros(len(st.ev), dtype=int)
    for j in range(len(st.ev)):
        u = st.ev_u[j]
        w, n = W[u]
        users, s, ratings = item_neighbors(st.rm, w, n, st.ev_i[j], k)
        raw[j] = predict_value(st.rm, "mcs", u, users, s, ratings, k)
        n_used[j] = min(k, len(users))
    return raw, n_used


def timed(fn):
    """Median wall-clock seconds of REPEATS runs, plus the last result."""
    times, result = [], None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), result


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def plot_np_per_user(per_user, K, path):
    d = per_user.sort_values("np10")
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    ax.bar(range(len(d)), d.np10 * 100, color=BLUE, width=0.75)
    ax.axhline(d.np10.mean() * 100, color=INK, linewidth=1.5, linestyle="--",
               label=f"Average NP@10 = {d.np10.mean() * 100:.1f}%")
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d.user_id, rotation=90, fontsize=7)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    style(ax, f"NP@10 per target user (K = {K}): share of global top-10 neighbours inside own cluster",
          "Target user (sorted by NP@10)", "NP@10 (%)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_np_vs_error(per_user, path):
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
    low = per_user.sort_values(["np10", "np40", "user_id"]).head(5)
    rest = per_user[~per_user.user_id.isin(low.user_id)]
    ax.scatter(rest.np10 * 100, rest.matched_delta, s=40, color=BLUE,
               edgecolors="white", linewidths=1, label="Other target users")
    ax.scatter(low.np10 * 100, low.matched_delta, s=48, color=ORANGE, edgecolors="white",
               linewidths=1, label="5 lowest-NP users: " + ", ".join(map(str, low.user_id)))
    ax.axhline(0, color=GREY, linewidth=1)
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Lower neighbour preservation vs. extra error from strict clustering",
          "NP@10 (%)", "MAE(strict cluster) − MAE(global), matched pairs per user")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_np_vs_k(np_by_k, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.plot(np_by_k.K, np_by_k.avg_np10 * 100, color=BLUE, linewidth=2, marker="o", markersize=7,
            label="Average NP@10")
    ax.plot(np_by_k.K, np_by_k.avg_candidates_kept_pct, color=ORANGE, linewidth=2, marker="o",
            markersize=7, label="Average % of candidate users kept")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    style(ax, "More clusters: fewer candidates and fewer preserved top-10 neighbours",
          "Number of clusters K", "Percent")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_relaxation(summary, path):
    d = summary.set_index("variant").loc[["strict"] + [f"relaxed_R{R}" for R in R_VALUES] + ["global"]]
    labels = ["Strict"] + [f"Relaxed R={R}" for R in R_VALUES] + ["Global"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150)
    for ax, col, title, ylabel in zip(axes, ["mae", "coverage_pct", "avg_np10"],
                                      ["MAE (all predicted pairs)", "Coverage (%)", "Average NP@10"],
                                      ["MAE (stars)", "Coverage (%)", "NP@10 (%)"]):
        vals = d[col] * (100 if col == "avg_np10" else 1)
        colors = [ORANGE] + [BLUE] * len(R_VALUES) + [GREY]
        ax.bar(range(len(d)), vals, color=colors, width=0.7)
        ax.set_ylim(0, vals.max() * 1.15)      # bars start at zero so heights are comparable
        for x, v in enumerate(vals):
            ax.text(x, v, f"{v:.3f}" if col == "mae" else f"{v:.1f}", ha="center", va="bottom",
                    fontsize=8, color=INK)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        style(ax, title, "Candidate search", ylabel)
    fig.suptitle("Strict vs. boundary-relaxed clustering vs. global CF (test set, 30 target users)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    METHOD, BETA, KNN, K = cfg["method"], cfg["beta"], cfg["k"], cfg["K"]
    assert METHOD == "mcs", "Section 3 uses mean-centred cosine"
    print(f"Config from Track C: method={METHOD}, beta={BETA}, k={KNN}, K={K}")

    d = load_data()
    targets = d["target_users"]
    st = Setting("final", d["train_full"], d["test"], targets.user_id)
    rm, m = st.rm, len(st.rm.user_ids)
    wide = pd.read_csv(S31 / "handoff_cluster_assignments_all_K.csv")
    assert (wide.user_id.to_numpy() == rm.user_ids).all(), "cluster file not aligned with matrix rows"
    labels = wide[f"cluster_K{K}"].to_numpy()
    sizes = np.bincount(labels, minlength=K)

    # Global discounted similarities of each target to everyone (reused below)
    G = {st.t_row[u]: st.weighted(METHOD, st.t_row[u], BETA) for u in st.target_ids}

    # ---- M1-M4: global top-10, cluster membership, NP@10 ---------------------
    top_rows_all, nb_rows, user_rows = {}, [], []
    for u in st.target_ids:
        r = st.t_row[u]
        w, n = G[r]
        rows, sims, ncom = top_global(w, n, TOP)
        top_rows_all[r] = rows
        np10, same = neighbor_preservation(rows, labels, r)
        rows40, _, _ = top_global(w, n, KNN)              # top-40 = the real neighbourhood size
        np40 = (labels[rows40] == labels[r]).mean()
        for rank, (v, s, c, sm) in enumerate(zip(rows, sims, ncom, same), start=1):
            nb_rows.append(dict(target_user=u, target_cluster=int(labels[r]), rank=rank,
                                neighbor=int(rm.user_ids[v]), neighbor_cluster=int(labels[v]),
                                same_cluster=bool(sm), discounted_similarity=s, n_common=int(c)))
        user_rows.append(dict(user_id=u, activity=targets.set_index("user_id").activity[u],
                              n_train=int(rm.n_ratings[r]), cluster=int(labels[r]),
                              cluster_size=int(sizes[labels[r]]), np10=np10, np40=np40))
    neighbors = pd.DataFrame(nb_rows)
    neighbors.to_csv(OUT / "M1_M2_global_top10_with_clusters.csv", index=False)
    per_user = pd.DataFrame(user_rows)

    # Consistency check with Track C's hand-off file (same neighbours, same order)
    tc = pd.read_csv(S2 / "handoff_global_top10_mcs.csv")
    same_lists = (tc.sort_values(["target_user", "rank"]).neighbor.to_numpy()
                  == neighbors.sort_values(["target_user", "rank"]).neighbor.to_numpy()).all()
    print("Global top-10 identical to Track C hand-off:", bool(same_lists))

    # ---- Predictions: global, strict, relaxed --------------------------------
    variants = {}
    # global
    variants["global"] = {u_r: G[u_r] for u_r in G}
    # strict: only own cluster
    cluster_rows = {c: np.flatnonzero(labels == c) for c in range(K)}
    variants["strict"] = {}
    for r in G:
        own = cluster_rows[labels[r]]
        own = own[own != r]
        variants["strict"][r] = (restrict(G[r][0], own), G[r][1])
    # relaxed: own cluster + R most similar outsiders
    outsiders = {}
    for R in R_VALUES:
        name = f"relaxed_R{R}"
        variants[name] = {}
        for r in G:
            own = cluster_rows[labels[r]]
            own = own[own != r]
            out_r = outside_top_r(G[r][0], G[r][1], labels, r, R)
            outsiders[(R, r)] = out_r
            variants[name][r] = (restrict(G[r][0], np.concatenate([own, out_r])), G[r][1])

    preds = {}
    for name, W in variants.items():
        pred_s, (raw, n_used) = timed(lambda W=W: predict_all(st, W, KNN))
        preds[name] = dict(raw=raw, n_used=n_used, pred_seconds=pred_s)

    # Consistency check with Track C's strict-cluster predictions at the selected K
    tcp = pd.read_csv(S31 / "handoff_predictions_clustered_vs_global_test.csv")
    tcp = tcp[tcp.K == K].sort_values(["user_id", "item_id"])
    strict_match = np.allclose(tcp.pred_cluster_raw.to_numpy(), preds["strict"]["raw"], equal_nan=True)
    global_match = np.allclose(tcp.pred_global_raw.to_numpy(), preds["global"]["raw"], equal_nan=True)
    print("Strict predictions identical to Track C:", strict_match, "| global:", global_match)

    # ---- Similarity-stage timings and comparison counts ----------------------
    def sim_global():
        return [similarity_to_all(rm, st.t_row[u], METHOD) for u in st.target_ids]
    blocks = {c: CandidateBlock(rm, cluster_rows[c]) for c in range(K)}

    def sim_strict():
        return [similarity_to_all(rm, st.t_row[u], METHOD, block=blocks[labels[st.t_row[u]]])
                for u in st.target_ids]

    # candidate blocks are built OFFLINE (outside the timer), as for strict clustering
    relaxed_blocks = {(R, st.t_row[u]): CandidateBlock(rm, np.concatenate(
        [cluster_rows[labels[st.t_row[u]]], outsiders[(R, st.t_row[u])]]))
        for R in R_VALUES for u in st.target_ids}

    def sim_relaxed_online(R):
        return [similarity_to_all(rm, st.t_row[u], METHOD, block=relaxed_blocks[(R, st.t_row[u])])
                for u in st.target_ids]

    t_sim = {"global": timed(sim_global)[0], "strict": timed(sim_strict)[0]}
    for R in R_VALUES:
        t_sim[f"relaxed_R{R}"] = timed(lambda R=R: sim_relaxed_online(R))[0]

    comps_global = len(st.target_ids) * (m - 1)
    comps_strict = int(sum(sizes[labels[st.t_row[u]]] - 1 for u in st.target_ids))

    # ---- M9 / summary table --------------------------------------------------
    all_pred = np.column_stack([~np.isnan(p["raw"]) for p in preds.values()]).all(axis=1)
    summary_rows = []
    for name, p in preds.items():
        full = score(st.ev_r, p["raw"])
        common = score(st.ev_r[all_pred], p["raw"][all_pred])
        if name == "global":
            avg_np, online, offline = 1.0, comps_global, 0
        elif name == "strict":
            avg_np, online, offline = per_user.np10.mean(), comps_strict, 0
        else:
            R = int(name.split("R")[1])
            kept = []
            for u in st.target_ids:
                r = st.t_row[u]
                cand = set(cluster_rows[labels[r]]) | set(outsiders[(R, r)])
                kept.append(np.isin(top_rows_all[r], list(cand)).sum() / TOP)
            avg_np, online, offline = float(np.mean(kept)), comps_strict + R * len(st.target_ids), comps_global
        summary_rows.append(dict(
            variant=name, n_requested=full["n_requested"], n_predicted=full["n_predicted"],
            coverage_pct=full["coverage_pct"], mae=full["mae"], rmse=full["rmse"],
            n_common_pairs=int(all_pred.sum()), mae_common=common["mae"], rmse_common=common["rmse"],
            avg_np10=avg_np, avg_neighbors_used=p["n_used"].mean(),
            online_similarity_comparisons=online, offline_similarity_comparisons=offline,
            sim_seconds_online=t_sim[name], pred_seconds=p["pred_seconds"]))
    summary = pd.DataFrame(summary_rows)
    summary["online_reduction_vs_global_pct"] = 100 * (1 - summary.online_similarity_comparisons / comps_global)
    summary.to_csv(OUT / "M9_strict_vs_relaxed_vs_global.csv", index=False)

    # ---- Per-user errors (M6, M7) --------------------------------------------
    ev = st.ev.copy()
    for name in preds:
        ev[f"pred_{name}"] = preds[name]["raw"]
        ev[f"used_{name}"] = preds[name]["n_used"]
    ev.to_csv(OUT / "M6_test_predictions_all_variants.csv", index=False)

    def user_mae(col):
        e = ev.dropna(subset=[col])
        return e.assign(err=(e.rating - e[col].clip(1, 5)).abs()).groupby("user_id").err.mean()

    for name in preds:
        per_user[f"mae_{name}"] = per_user.user_id.map(user_mae(f"pred_{name}"))
        cov = ev.groupby("user_id")[f"pred_{name}"].apply(lambda s: 100 * s.notna().mean())
        per_user[f"coverage_{name}"] = per_user.user_id.map(cov)
    per_user["delta_mae_strict"] = per_user.mae_strict - per_user.mae_global
    for R in R_VALUES:
        per_user[f"delta_mae_relaxed_R{R}_vs_strict"] = per_user[f"mae_relaxed_R{R}"] - per_user.mae_strict
    # Match every variant on the same observed requests before taking user means.
    shared = ev.loc[all_pred]
    per_user["n_common"] = per_user.user_id.map(shared.groupby("user_id").size()).fillna(0).astype(int)
    for name in preds:
        error = (shared.rating - shared[f"pred_{name}"].clip(1, 5)).abs()
        per_user[f"matched_mae_{name}"] = per_user.user_id.map(error.groupby(shared.user_id).mean())
    per_user["matched_delta"] = per_user.matched_mae_strict - per_user.matched_mae_global
    changes = []
    for R in R_VALUES:
        delta = per_user[f"matched_mae_relaxed_R{R}"] - per_user.matched_mae_strict
        per_user[f"matched_delta_R{R}"] = delta
        for scope, diff in [("matched", delta), ("own", per_user[f"delta_mae_relaxed_R{R}_vs_strict"])]:
            changes.append(dict(R=R, subset=scope, improved=int((diff < -1e-12).sum()),
                                worse=int((diff > 1e-12).sum()), unchanged=int((diff.abs() <= 1e-12).sum())))
    pd.DataFrame(changes).to_csv(OUT / "Q37_user_changes.csv", index=False)
    per_user.to_csv(OUT / "M3_M4_per_user_np10_and_errors.csv", index=False)

    # M5 + M6: five users with the lowest NP@10. Many users tie at 0, so ties are
    # broken by NP@40 (preservation of the full k=40 neighbourhood), then user id.
    low5 = per_user.sort_values(["np10", "np40", "user_id"]).head(5)
    low5.to_csv(OUT / "M5_lowest_np10_users.csv", index=False)
    low5_pairs = ev[ev.user_id.isin(low5.user_id)][
        ["user_id", "item_id", "rating", "pred_global", "pred_strict", "used_global", "used_strict"]].copy()
    low5_pairs["abs_err_global"] = (low5_pairs.rating - low5_pairs.pred_global.clip(1, 5)).abs()
    low5_pairs["abs_err_strict"] = (low5_pairs.rating - low5_pairs.pred_strict.clip(1, 5)).abs()
    low5_pairs["common"] = all_pred[low5_pairs.index]
    low5_pairs.to_csv(OUT / "M6_lowest5_global_vs_strict_pairs.csv", index=False)

    # M7: is low NP@10 associated with larger error?
    x, y = per_user.np10, per_user.matched_delta
    hi_np = per_user.np10 > 0              # median NP@10 is 0, so split at 0
    m7 = pd.DataFrame({"statistic": [
        "pearson_r(NP@10, MAE_strict - MAE_global)", "spearman_rho(NP@10, MAE_strict - MAE_global)",
        "mean delta MAE, users with NP@10 = 0", "mean delta MAE, users with NP@10 > 0",
        "number of users with NP@10 = 0", "pearson_r(NP@40, MAE_strict - MAE_global)",
        "pearson_r(NP@10, MAE_strict)"],
        "value": [pearson(x, y), pearson(x.rank(), y.rank()),
                  y[~hi_np].mean(), y[hi_np].mean(), int((~hi_np).sum()),
                  pearson(per_user.np40, y), pearson(x, per_user.matched_mae_strict)]})
    m7["subset"] = "matched"
    m7["n_common"] = len(shared)
    m7.to_csv(OUT / "M7_np10_vs_error.csv", index=False)

    # ---- Q3.5: outsiders more similar than insiders --------------------------
    q35 = []
    for u in st.target_ids:
        r = st.t_row[u]
        w = G[r][0]
        own = (labels == labels[r]); own[r] = False
        ins = w[own & ~np.isnan(w)]                         # defined similarities inside the cluster
        best_out = np.nanmax(w[labels != labels[r]])        # most similar user outside the cluster
        q35.append(dict(user_id=u, best_outside_DS=best_out, median_inside_DS=np.median(ins),
                        pct_insiders_less_similar_than_best_outsider=100 * (ins < best_out).mean()))
    pd.DataFrame(q35).to_csv(OUT / "Q35_outside_vs_inside_similarity.csv", index=False)

    # ---- Q3.6 / Q3.8: NP@10 and candidates kept for every K -------------------
    k_rows = []
    for Kx in cfg["K_list"]:
        lab = wide[f"cluster_K{Kx}"].to_numpy()
        szx = np.bincount(lab, minlength=Kx)
        nps = [neighbor_preservation(top_rows_all[st.t_row[u]], lab, st.t_row[u])[0] for u in st.target_ids]
        kept = [100 * (szx[lab[st.t_row[u]]] - 1) / (m - 1) for u in st.target_ids]
        k_rows.append(dict(K=Kx, avg_np10=np.mean(nps), min_np10=np.min(nps),
                           users_with_np10_zero=int(np.sum(np.array(nps) == 0)),
                           avg_candidates_kept_pct=np.mean(kept),
                           avg_candidates_removed_pct=100 - np.mean(kept),
                           np10_ratio_to_random=np.mean(nps) * 100 / np.mean(kept)))
    np_by_k = pd.DataFrame(k_rows)
    np_by_k.to_csv(OUT / "Q38_np10_by_K.csv", index=False)

    # ---- Figures --------------------------------------------------------------
    plot_np_per_user(per_user, K, OUT / "M4_np10_per_user.png")
    plot_np_vs_error(per_user, OUT / "M7_np10_vs_delta_mae.png")
    plot_np_vs_k(np_by_k, OUT / "Q38_np10_vs_K.png")
    plot_relaxation(summary, OUT / "M9_strict_vs_relaxed.png")

    json.dump({**cfg, "R_values": R_VALUES, "top": TOP, "repeats_for_timing": REPEATS,
               "global_top10_matches_trackC": bool(same_lists),
               "strict_predictions_match_trackC": bool(strict_match),
               "global_predictions_match_trackC": bool(global_match)},
              open(OUT / "run_config.json", "w"), indent=2)

    # ---- Console summary ------------------------------------------------------
    pd.set_option("display.width", 220)
    print(f"\nAverage NP@10 (K={K}): {per_user.np10.mean():.3f}   min {per_user.np10.min():.1f}  max {per_user.np10.max():.1f}")
    print("\nLowest-5 NP@10 users:\n", low5[["user_id", "activity", "n_train", "cluster", "cluster_size", "np10", "np40",
                                             "matched_mae_global", "matched_mae_strict", "coverage_strict"]].round(3).to_string(index=False))
    print("\nM7:\n", m7.round(3).to_string(index=False))
    print("\nM9:\n", summary[["variant", "n_predicted", "coverage_pct", "mae", "rmse", "mae_common", "rmse_common",
                             "avg_np10", "online_similarity_comparisons", "online_reduction_vs_global_pct",
                             "sim_seconds_online", "pred_seconds"]].round(4).to_string(index=False))
    for R in R_VALUES:
        c = per_user[f"matched_delta_R{R}"]
        print(f"R={R}: matched users improved {int((c < -1e-12).sum())}, worse {int((c > 1e-12).sum())}, unchanged {int((c.abs() <= 1e-12).sum())}")
    print("\nNP@10 by K:\n", np_by_k.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
