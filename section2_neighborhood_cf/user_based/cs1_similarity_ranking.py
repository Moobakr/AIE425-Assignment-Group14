"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 2 Part 1, Case study 1: Similarity Ranking Reversal
Author: kareem osama (222101196)

Tasks covered (spec Section 6.2, Part 1, Case study 1):
  1-2  raw cosine, mean-centered cosine (MCS), Pearson for the 30 target users
  3    top-10 positively similar eligible neighbours for each method
  4    >= 5 cases where neighbour identity / ordering changes substantially
  5    >= 2 cases with ratings, centering calculations, similarities, rankings
  6    predictions of the targets' held-out ratings (k = 10, no discount)
  7    MAE, RMSE, coverage of the three methods
"Eligible neighbour" = another user with >= 2 co-rated training movies, defined
(non-NaN) and POSITIVE similarity.  Run:  python cs1_similarity_ranking.py
Outputs -> results/section2_part1/cs1_*
"""
import itertools
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ubcf import (COLORS, INK, K_TOP, METHOD_NAMES, METHODS, RESULTS, Setting,
                  load_data, run_config, score, style_axes, top_global)

SUBSTANTIAL_MAX_SHARED = 5   # "substantial change" = at most 5 of the 10 neighbours in common
PAIRS = [("cosine", "mcs"), ("cosine", "pcc"), ("mcs", "pcc")]


def full_rank(S, method, u_row):
    """Rank (1 = best) of every positive-similarity user, ties as in top_global."""
    w, n = S.weighted(method, u_row)
    idx, _, _ = top_global(w, n, k=len(w))
    return {int(v): r for r, v in enumerate(idx, 1)}


def explain_pair(S, by_user, u_id, v_id, max_rows=15):
    """Markdown block: co-rated ratings, centering, sums and the three similarities
    computed in plain Python (independent of the fast matrix code)."""
    ru, rv = by_user[u_id], by_user[v_id]
    P = sorted(set(ru) & set(rv))
    mu, mv = S.rm.mean[S.rm.u_index[u_id]], S.rm.mean[S.rm.u_index[v_id]]
    mPu, mPv = sum(ru[i] for i in P) / len(P), sum(rv[i] for i in P) / len(P)
    cu = [ru[i] - mu for i in P]; cv = [rv[i] - mv for i in P]
    pu = [ru[i] - mPu for i in P]; pv = [rv[i] - mPv for i in P]
    a = [ru[i] for i in P]; b = [rv[i] for i in P]
    dot = lambda x, y: sum(p * q for p, q in zip(x, y))
    sims = {}
    for name, x, y in [("cosine", a, b), ("mcs", cu, cv), ("pcc", pu, pv)]:
        den = math.sqrt(dot(x, x)) * math.sqrt(dot(y, y))
        sims[name] = dot(x, y) / den if den > 1e-12 else float("nan")
    L = [f"**Target {u_id} vs candidate {v_id}** - co-rated movies |P| = {len(P)}",
         f"- mean_u (all training ratings of {u_id}) = {mu:.4f};  mean_v (all of {v_id}) = {mv:.4f}",
         f"- mean over the co-rated movies only:  u = {mPu:.4f},  v = {mPv:.4f}", "",
         "| movie | r_u | r_v | MCS: r_u-mean_u | MCS: r_v-mean_v | PCC: r_u-mean_P(u) | PCC: r_v-mean_P(v) |",
         "|---|---|---|---|---|---|---|"]
    for j, i in enumerate(P[:max_rows]):
        L.append(f"| {i} | {a[j]:.0f} | {b[j]:.0f} | {cu[j]:+.3f} | {cv[j]:+.3f} | {pu[j]:+.3f} | {pv[j]:+.3f} |")
    if len(P) > max_rows:
        L.append(f"| ... | | | | | | |  (only the first {max_rows} of {len(P)} movies are listed; all {len(P)} are in the sums)")
    L += ["",
          f"- raw cosine = {dot(a,b):.3f} / ( sqrt({dot(a,a):.3f}) * sqrt({dot(b,b):.3f}) ) = **{sims['cosine']:.4f}**",
          f"- MCS        = {dot(cu,cv):.3f} / ( sqrt({dot(cu,cu):.3f}) * sqrt({dot(cv,cv):.3f}) ) = **{sims['mcs']:.4f}**",
          f"- Pearson    = {dot(pu,pv):.3f} / ( sqrt({dot(pu,pu):.3f}) * sqrt({dot(pv,pv):.3f}) ) = **{sims['pcc']:.4f}**", ""]
    # cross-check against the fast implementation
    for m in METHODS:
        fast = S.sim(m, S.rm.u_index[u_id])[0][S.rm.u_index[v_id]]
        assert (math.isnan(fast) and math.isnan(sims[m])) or abs(fast - sims[m]) < 1e-9, (m, fast, sims[m])
    return "\n".join(L)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    d = load_data()
    tids = d["target_users"].user_id.tolist()
    S = Setting("test", d["train_full"], d["test"], tids)        # train 80% -> test 20%
    V = Setting("val", d["train_fit"], d["val"], tids)           # train 64% -> val 16%
    by_user = {u: dict(zip(g.item_id, g.rating)) for u, g in d["train_full"].groupby("user_id")}

    # ---- steps 1-3: top-10 lists -------------------------------------------------
    rows, lists = [], {}
    for u in tids:
        for m in METHODS:
            w, n = S.weighted(m, S.t_row[u])
            idx, s, nn = top_global(w, n, K_TOP)
            lists[(u, m)] = [int(S.rm.user_ids[v]) for v in idx]
            for r, (v, ss, c) in enumerate(zip(idx, s, nn), 1):
                rows.append(dict(target_user=u, method=m, rank=r, neighbor=int(S.rm.user_ids[v]),
                                 similarity=ss, n_common=int(c),
                                 neighbor_n_train_ratings=int(S.rm.n_ratings[v]),
                                 neighbor_mean_rating=S.rm.mean[v]))
    pd.DataFrame(rows).to_csv(RESULTS / "cs1_top10_neighbors.csv", index=False)

    # ---- step 4: where do the lists differ? -------------------------------------
    ov = []
    for u in tids:
        for a, b in PAIRS:
            A, B = lists[(u, a)], lists[(u, b)]
            shared = [x for x in A if x in B]
            shift = np.mean([abs(A.index(x) - B.index(x)) for x in shared]) if shared else np.nan
            ov.append(dict(target_user=u, method_a=a, method_b=b, shared_in_top10=len(shared),
                           pct_replaced=100.0 * (K_TOP - len(shared)) / K_TOP,
                           mean_abs_rank_shift_of_shared=shift,
                           same_top1=A[0] == B[0],
                           substantial=len(shared) <= SUBSTANTIAL_MAX_SHARED))
    ov = pd.DataFrame(ov)
    ov.to_csv(RESULTS / "cs1_neighbor_overlap_all.csv", index=False)
    summ = ov.groupby(["method_a", "method_b"]).agg(
        mean_shared=("shared_in_top10", "mean"), min_shared=("shared_in_top10", "min"),
        mean_pct_replaced=("pct_replaced", "mean"),
        n_substantial_cases=("substantial", "sum"), n_same_top1=("same_top1", "sum")).reset_index()
    summ.to_csv(RESULTS / "cs1_neighbor_overlap_summary.csv", index=False)
    cases = ov.sort_values(["shared_in_top10", "mean_abs_rank_shift_of_shared"],
                           ascending=[True, False]).head(15)
    cases.to_csv(RESULTS / "cs1_ranking_reversal_cases.csv", index=False)
    n_sub = int(ov.substantial.sum())
    print(f"Substantial changes (<= {SUBSTANTIAL_MAX_SHARED}/10 neighbours shared): {n_sub} of {len(ov)} (target, method-pair) cases")
    print(summ.round(2).to_string(index=False))

    # ---- step 5: two fully worked examples --------------------------------------
    pick, seen = [], set()
    for _, r in cases.iterrows():
        if r.target_user not in seen:
            pick.append(r); seen.add(r.target_user)
        if len(pick) == 2:
            break
    md = ["# CS1 worked examples (target users with the largest neighbour-list changes)",
          "Similarities use training ratings only (train_full). Every number in the calculation blocks is computed in plain "
          "Python and asserted equal to the fast matrix implementation.", ""]
    for r in pick:
        u, a, b = int(r.target_user), r.method_a, r.method_b
        md += [f"## Target user {u}: {METHOD_NAMES[a]} vs {METHOD_NAMES[b]}",
               f"Only {int(r.shared_in_top10)} of the 10 neighbours are common to the two lists "
               f"({r.pct_replaced:.0f}% replaced); same top-1 neighbour: {bool(r.same_top1)}.", "",
               "### Top-10 neighbour lists (neighbour id, similarity, co-rated movies)", "",
               "| rank | " + " | ".join(METHOD_NAMES[m] for m in METHODS) + " |", "|---|---|---|---|"]
        tl = {m: S.weighted(m, S.t_row[u]) for m in METHODS}
        for k in range(K_TOP):
            cells = []
            for m in METHODS:
                idx, s, nn = top_global(*tl[m], K_TOP)
                cells.append(f"{int(S.rm.user_ids[idx[k]])} ({s[k]:.3f}, n={int(nn[k])})")
            md.append(f"| {k+1} | " + " | ".join(cells) + " |")
        md += ["", "### Rank of the compared neighbours under each method (blank = not a positive eligible neighbour)", "",
               "| neighbour | " + " | ".join(METHOD_NAMES[m] + " rank" for m in METHODS) + " |", "|---|---|---|---|"]
        ranks = {m: full_rank(S, m, S.t_row[u]) for m in METHODS}
        show = []
        for m in (a, b):
            show += lists[(u, m)][:3]
        for v in dict.fromkeys(show):
            md.append(f"| {v} | " + " | ".join(str(ranks[m].get(S.rm.u_index[v], "")) for m in METHODS) + " |")
        md += ["", "### Calculations for the best neighbour of each method", ""]
        for v in dict.fromkeys([lists[(u, a)][0], lists[(u, b)][0]]):
            md += [explain_pair(S, by_user, u, v), ""]
    (RESULTS / "cs1_worked_examples.md").write_text("\n".join(md), encoding="utf-8")

    # ---- steps 6-7: predictions and metrics (k = 10, no discount) ---------------
    metric_rows, preds_test, per_user, runtime = [], {}, [], []
    for setting in (S, V):
        res = {m: run_config(setting, m, ks=[K_TOP]) for m in METHODS}
        raw = {m: res[m]["raw"][K_TOP] for m in METHODS}
        common = ~np.isnan(np.vstack([raw[m] for m in METHODS])).any(axis=0)
        for m in METHODS:
            sub_full = score(setting.ev_r, raw[m])
            sub_com = score(setting.ev_r[common], raw[m][common])
            metric_rows.append(dict(setting=setting.name, method=m, subset="own predicted pairs", **sub_full))
            metric_rows.append(dict(setting=setting.name, method=m, subset="pairs predicted by all 3", **sub_com))
        if setting is S:
            preds_test = raw
            for m in METHODS:
                runtime.append(dict(method=m, n_targets=len(tids),
                                    similarity_seconds=S.sim_seconds[m], prediction_seconds=res[m]["pred_seconds"]))
            for u in tids:
                msk = setting.ev.user_id.to_numpy() == u
                row = dict(user_id=u, n_test=int(msk.sum()))
                for m in METHODS:
                    sc = score(setting.ev_r[msk], raw[m][msk])
                    row[f"mae_{m}"], row[f"coverage_{m}"] = sc["mae"], sc["coverage_pct"]
                per_user.append(row)
    pd.DataFrame(metric_rows).to_csv(RESULTS / "cs1_prediction_metrics.csv", index=False)
    pu = pd.DataFrame(per_user).merge(d["target_users"][["user_id", "activity"]], on="user_id")
    pu.to_csv(RESULTS / "cs1_per_user_mae.csv", index=False)
    pd.DataFrame(runtime).to_csv(RESULTS / "cs1_runtime.csv", index=False)
    out = S.ev[["user_id", "item_id", "rating"]].rename(columns={"rating": "actual"}).copy()
    for m in METHODS:
        out[f"pred_{m}_raw"] = preds_test[m]
    out.to_csv(RESULTS / "cs1_predictions_test.csv", index=False)

    mt = pd.DataFrame(metric_rows)
    print(mt.round(4).to_string(index=False))
    print(pd.DataFrame(runtime).round(3).to_string(index=False))

    # ---- figures ----------------------------------------------------------------
    own = mt[(mt.setting == "test") & (mt.subset == "own predicted pairs")].set_index("method")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, key in zip(axes, ["mae", "rmse"]):
        vals = [own.loc[m, key] for m in METHODS]
        bars = ax.bar(range(3), vals, color=[COLORS[m] for m in METHODS], width=0.6)
        ax.set_xticks(range(3)); ax.set_xticklabels([METHOD_NAMES[m].replace(" ", "\n", 1) for m in METHODS])
        ax.set_ylim(0, max(vals) * 1.18)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", color=INK)
        style_axes(ax, f"{key.upper()} on test ratings (k=10, no discount)", "", key.upper())
    fig.tight_layout(); fig.savefig(RESULTS / "cs1_fig_mae_rmse.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for j, (a, b) in enumerate(PAIRS):
        sub = ov[(ov.method_a == a) & (ov.method_b == b)]
        ax.scatter(np.full(len(sub), j) + np.linspace(-0.25, 0.25, len(sub)), sub.shared_in_top10,
                   s=45, color="#7a8fb3", edgecolor="white", linewidth=1.2, zorder=3)
        ax.hlines(sub.shared_in_top10.mean(), j - 0.32, j + 0.32, color=INK, linewidth=2, zorder=4)
        ax.text(j + 0.36, sub.shared_in_top10.mean(), f"mean {sub.shared_in_top10.mean():.1f}", va="center", color=INK, fontsize=9)
    ax.axhline(SUBSTANTIAL_MAX_SHARED, color="#999999", linestyle="--", linewidth=1)
    ax.text(-0.45, SUBSTANTIAL_MAX_SHARED + 0.15, "5 shared = 50% replaced", color="#666666", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{METHOD_NAMES[a]}\nvs {METHOD_NAMES[b]}" for a, b in PAIRS], fontsize=8)
    ax.set_xlim(-0.5, 2.9); ax.set_ylim(-0.3, 10.5)
    style_axes(ax, "Neighbours shared by two methods' top-10 lists (one dot per target user)", "", "shared neighbours out of 10")
    fig.tight_layout(); fig.savefig(RESULTS / "cs1_fig_neighbor_overlap.png", dpi=200); plt.close(fig)
    print("CS1 done ->", RESULTS)


if __name__ == "__main__":
    main()
