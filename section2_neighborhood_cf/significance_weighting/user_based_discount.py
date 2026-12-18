"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 2 Part 1, Case study 2: The Discount Factor (user-based)
Author: kareem osama (222101196)

Discounted similarity (Lecture 8):  DS(u,v) = sim(u,v) * min(|P|, beta) / beta,
|P| = number of co-rated movies.  Applied to raw cosine, MCS and Pearson.

Tasks covered:
  2    is beta in {5,10,20,40} meaningful for the observed overlaps?   -> cs2_overlap_distribution.csv
  3-4  top-10 lists after discounting, % of neighbours replaced         -> cs2_neighbor_replacement*.csv
  5-6  MAE / RMSE / coverage before and after discounting               -> cs2_beta_sweep.csv
  7    best beta chosen on VALIDATION data (criterion below)            -> best_config.json
  8    >= 2 examples that improve, >= 2 that get worse                  -> cs2_examples.md
  9    negative / undefined similarities                                -> cs2_negative_similarity.csv
Selection criterion: for each similarity measure, the beta in {5,10,20,40} with the lowest
validation RMSE, computed on the validation pairs predicted under EVERY candidate setting
(identical pairs for all betas, so no setting is rewarded for predicting fewer/easier pairs);
ties -> lower MAE -> smaller beta.  k = 10 throughout (CS3 varies k afterwards).
Supplementary (labelled): a 'hard' variant that drops neighbours with fewer than beta
co-rated movies, used only to show how coverage can fall (Q2.5).
Run:  python user_based_discount.py      (after cs1; independent of cs1 outputs)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "user_based"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ubcf import (BETAS, COLORS, INK, K_TOP, METHOD_NAMES, METHODS, RESULTS, Setting,
                  item_neighbors, load_data, run_config, score, style_axes, top_global)

K = K_TOP


def overlap_distribution(S):
    """Overlap |P| between every target and every other user (defined similarities)."""
    allp, top = [], {m: [] for m in METHODS}
    for u in S.target_ids:
        r = S.t_row[u]
        s, n = S.sim("pcc", r)
        allp.append(n[~np.isnan(s)])
        for m in METHODS:
            w, nn = S.weighted(m, r)
            top[m].append(top_global(w, nn, K)[2])
    allp = np.concatenate(allp)
    rows = []
    for q in [0, 5, 25, 50, 75, 95, 100]:
        rows.append(dict(scope="all target-candidate pairs with defined Pearson", metric=f"percentile_{q}", value=np.percentile(allp, q)))
    rows.append(dict(scope="all target-candidate pairs with defined Pearson", metric="n_pairs", value=len(allp)))
    for b in BETAS:
        rows.append(dict(scope="all target-candidate pairs with defined Pearson", metric=f"pct_pairs_overlap_below_beta_{b}", value=100 * np.mean(allp < b)))
    for m in METHODS:
        t = np.concatenate(top[m])
        rows.append(dict(scope=f"undiscounted top-10 neighbours, {m}", metric="median_overlap", value=float(np.median(t))))
        for b in BETAS:
            rows.append(dict(scope=f"undiscounted top-10 neighbours, {m}", metric=f"pct_overlap_below_beta_{b}", value=100 * np.mean(t < b)))
    return allp, pd.DataFrame(rows)


def neighbor_detail(S, method, u_row, i_col, beta):
    """[(neighbour id, raw sim, n_common, sim used, rating of the item)] for the k neighbours."""
    w, n = S.weighted(method, u_row, beta, "discount")
    users, s, r = item_neighbors(S.rm, w, n, i_col, K)
    raw = S.sim(method, u_row)[0]
    return [(int(S.rm.user_ids[v]), raw[v], int(n[v]), s[j], r[j]) for j, v in enumerate(users)]


def fmt(det):
    return "; ".join(f"v{v}: sim={a:.3f}, |P|={c}, used={b:.3f}, rated {r:.0f}" for v, a, c, b, r in det)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    d = load_data()
    tids = d["target_users"].user_id.tolist()
    S = Setting("test", d["train_full"], d["test"], tids)
    V = Setting("val", d["train_fit"], d["val"], tids)

    # ---- task 2: overlap distribution -------------------------------------------
    allp, ovdf = overlap_distribution(S)
    ovdf.to_csv(RESULTS / "cs2_overlap_distribution.csv", index=False)
    print(ovdf.round(2).to_string(index=False))

    # ---- tasks 3-4: neighbour replacement ----------------------------------------
    rep = []
    rankings = []
    for u in tids:
        r = S.t_row[u]
        for m in METHODS:
            b0 = top_global(*S.weighted(m, r), K)
            before = set(b0[0].tolist())
            for beta in BETAS:
                a1 = top_global(*S.weighted(m, r, beta), K)
                for rank, (v, weight, count) in enumerate(zip(*a1), 1):
                    rankings.append(dict(target_user=u, method=m, beta=beta, rank=rank,
                                         neighbor=S.rm.user_ids[v], n_common=int(count),
                                         similarity=S.sim(m, r)[0][v], weight=weight))
                rep.append(dict(target_user=u, method=m, beta=beta,
                                pct_replaced=100 * (K - len(before & set(a1[0].tolist()))) / K,
                                mean_overlap_before=float(b0[2].mean()), mean_overlap_after=float(a1[2].mean()),
                                mean_sim_before=float(b0[1].mean()), mean_discounted_sim_after=float(a1[1].mean())))
    pd.DataFrame(rankings).to_csv(RESULTS / "cs2_discounted_top10.csv", index=False)
    rep = pd.DataFrame(rep)
    rep.to_csv(RESULTS / "cs2_neighbor_replacement_per_user.csv", index=False)
    rep_s = rep.groupby(["method", "beta"]).agg(
        mean_pct_replaced=("pct_replaced", "mean"), median_pct_replaced=("pct_replaced", "median"),
        users_with_100pct_replaced=("pct_replaced", lambda x: int((x == 100).sum())),
        mean_overlap_before=("mean_overlap_before", "mean"), mean_overlap_after=("mean_overlap_after", "mean")).reset_index()
    rep_s.to_csv(RESULTS / "cs2_neighbor_replacement_summary.csv", index=False)
    print(rep_s.round(2).to_string(index=False))

    # ---- tasks 5-6: beta sweep (k = 10) -------------------------------------------
    configs = [("discount", None)] + [("discount", b) for b in BETAS] + [("hard", b) for b in BETAS]
    prediction_rows = []
    results = {}      # (setting name, method, mode, beta) -> raw predictions (k=10)
    for setting in (V, S):
        for m in METHODS:
            for mode, beta in configs:
                run = run_config(setting, m, beta, mode, ks=[K])
                raw = run["raw"][K]
                results[(setting.name, m, mode, beta)] = raw
                prediction_rows.append(setting.ev[["user_id", "item_id", "rating"]].assign(
                    setting=setting.name, method=m, mode=mode, beta=beta or "none", k=K,
                    pred_raw=raw, pred_clipped=np.clip(raw, 1, 5), n_used=run["n_used"][K]))
    pd.concat(prediction_rows).to_csv(RESULTS / "cs2_predictions.csv", index=False)
    rows = []
    for setting in (V, S):
        for m in METHODS:
            # identical pairs for the primary (discount) family: predicted under every candidate
            fam = [results[(setting.name, m, "discount", b)] for b in [None] + BETAS]
            common = ~np.isnan(np.vstack(fam)).any(axis=0)
            for mode, beta in configs:
                raw = results[(setting.name, m, mode, beta)]
                own = score(setting.ev_r, raw)
                row = dict(setting=setting.name, method=m, mode=mode, beta="none" if beta is None else beta,
                           k=K, **own)
                if mode == "discount":
                    c = score(setting.ev_r[common], raw[common])
                    row.update(common_n=c["n_predicted"], common_mae=c["mae"], common_rmse=c["rmse"])
                rows.append(row)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(RESULTS / "cs2_beta_sweep.csv", index=False)
    print(sweep.round(4).to_string(index=False))

    # ---- task 7: choose beta on validation ----------------------------------------
    best = {}
    for m in METHODS:
        v = sweep[(sweep.setting == "val") & (sweep.method == m) & (sweep["mode"] == "discount") & (sweep.beta != "none")].copy()
        v["beta"] = v.beta.astype(int)
        v = v.sort_values(["common_rmse", "common_mae", "beta"]).iloc[0]
        base = sweep[(sweep.setting == "val") & (sweep.method == m) & (sweep["mode"] == "discount") & (sweep.beta == "none")].iloc[0]
        best[m] = dict(beta=int(v.beta), val_common_rmse=float(v.common_rmse), val_common_mae=float(v.common_mae),
                       val_rmse_no_discount_same_pairs=float(base.common_rmse),
                       discount_helps_on_validation=bool(v.common_rmse < base.common_rmse))
    overall = min(METHODS, key=lambda m: (best[m]["val_common_rmse"], best[m]["val_common_mae"]))
    cfg = {"criterion": "lowest validation RMSE over identical validation pairs (ties: MAE, then smaller beta); k=10",
           "per_method": best, "overall_best_method": overall, "overall_best_beta": best[overall]["beta"]}
    (RESULTS / "best_config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2))

    # ---- task 8: examples where discounting helps / hurts (test, selected beta vs none) ----
    md = ["# CS2 examples: discounting vs no discounting (test pairs, k=10)",
          "For each similarity measure the selected beta (from validation) is compared with no discount.",
          "Error = |actual - clipped prediction|. 'used' = similarity used to rank/weight neighbours.", ""]
    ex_rows = []
    for m in METHODS:
        b = best[m]["beta"]
        p0 = np.clip(results[("test", m, "discount", None)], 1, 5)
        p1 = np.clip(results[("test", m, "discount", b)], 1, 5)
        e0, e1 = np.abs(S.ev_r - p0), np.abs(S.ev_r - p1)
        diff = e0 - e1                                    # > 0: discounting improved
        ok = ~np.isnan(diff)
        md += [f"## {METHOD_NAMES[m]} (selected beta = {b})",
               f"Pairs improved: {int((diff[ok] > 1e-12).sum())}, worsened: {int((diff[ok] < -1e-12).sum())}, "
               f"unchanged error: {int((np.abs(diff[ok]) <= 1e-12).sum())} of {int(ok.sum())}; "
               f"mean absolute error change {np.nanmean(diff):+.4f} (positive = better).", ""]
        order = np.argsort(np.where(ok, diff, 0))
        for label, sel in [("improved", order[::-1][:5]), ("worsened", order[:5])]:
            sign = 1 if label == "improved" else -1
            sel = [j for j in sel if sign * diff[j] > 1e-12]
            md.append(f"### Top {len(sel)} pairs where discounting {label} the prediction")
            for j in sel:
                u, i = int(S.ev.user_id[j]), int(S.ev.item_id[j])
                ex_rows.append(dict(method=m, beta=b, outcome=label, user_id=u, item_id=i, actual=S.ev_r[j],
                                    pred_no_discount=p0[j], pred_discounted=p1[j], abs_err_before=e0[j], abs_err_after=e1[j]))
                md += [f"- user {u}, movie {i}: actual {S.ev_r[j]:.0f}; prediction {p0[j]:.3f} -> {p1[j]:.3f} "
                       f"(error {e0[j]:.3f} -> {e1[j]:.3f}).",
                       f"  - before: {fmt(neighbor_detail(S, m, S.ev_u[j], S.ev_i[j], None))}",
                       f"  - after (beta={b}): {fmt(neighbor_detail(S, m, S.ev_u[j], S.ev_i[j], b))}"]
            md.append("")
    (RESULTS / "cs2_examples.md").write_text("\n".join(md), encoding="utf-8")
    pd.DataFrame(ex_rows).to_csv(RESULTS / "cs2_examples.csv", index=False)

    # ---- task 9: negative and undefined similarities ------------------------------
    neg = []
    example = None
    for m in METHODS:
        tot = und_few = und_zero = pos = negc = zero = 0
        shrunk = {b: 0 for b in BETAS}
        before_vals, after_vals = [], {b: [] for b in BETAS}
        flips = 0
        for u in tids:
            s, n = S.sim(m, S.t_row[u])
            cand = np.ones(len(s), dtype=bool); cand[S.t_row[u]] = False
            tot += int(cand.sum())
            und_few += int((cand & (n < 2)).sum())
            und_zero += int((cand & (n >= 2) & np.isnan(s)).sum())
            dfn = cand & ~np.isnan(s)
            pos += int((dfn & (s > 0)).sum()); negc += int((dfn & (s < 0)).sum()); zero += int((dfn & (s == 0)).sum())
            ng = dfn & (s < 0)
            before_vals.append(s[ng])
            for b in BETAS:
                w, _ = S.weighted(m, S.t_row[u], b)
                shrunk[b] += int((ng & (n < b)).sum())
                after_vals[b].append(w[ng])
                flips += int(((np.sign(w[dfn]) != np.sign(s[dfn]))).sum())
            if m == "pcc" and ng.any():          # a concrete example for Q2.4: strongest negative with small overlap
                cand_idx = np.flatnonzero(ng & (n <= 10))
                if len(cand_idx):
                    v = cand_idx[np.argmin(s[cand_idx])]
                    if example is None or s[v] < example[2]:
                        example = (u, int(S.rm.user_ids[v]), float(s[v]), int(n[v]))
        bv = np.concatenate(before_vals)
        row = dict(method=m, candidates=tot, undefined_fewer_than_2_corated=und_few,
                   undefined_zero_variance_or_denominator=und_zero, positive=pos, negative=negc, exactly_zero=zero,
                   sign_flips_after_discount=flips,
                   mean_negative_similarity_before=float(bv.mean()) if len(bv) else np.nan)
        for b in BETAS:
            row[f"pct_negative_with_overlap_below_{b}"] = 100 * shrunk[b] / negc if negc else np.nan
            av = np.concatenate(after_vals[b])
            row[f"mean_negative_similarity_after_beta_{b}"] = float(av.mean()) if len(av) else np.nan
        neg.append(row)
    negdf = pd.DataFrame(neg)
    negdf.to_csv(RESULTS / "cs2_negative_similarity.csv", index=False)
    print(negdf.round(3).T.to_string())
    if example:
        u, v, sv, nv = example
        ex = {"target_user": u, "candidate": v, "pearson": sv, "n_common": nv,
              **{f"discounted_beta_{b}": sv * min(nv, b) / b for b in BETAS}}
        pd.DataFrame([ex]).to_csv(RESULTS / "cs2_negative_example.csv", index=False)
        print("negative-similarity example:", ex)

    # ---- figures -------------------------------------------------------------------
    labels = ["none"] + [str(b) for b in BETAS]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axes[0]
    ax.hist(allp[allp <= 100], bins=np.arange(0, 101, 2), color="#b7c9e6", edgecolor="white")
    top_y = ax.get_ylim()[1]
    for b, frac in zip(BETAS, [0.97, 0.85, 0.73, 0.61]):
        ax.axvline(b, color=INK, linestyle="--", linewidth=1)
        ax.text(b + 1.0, top_y * frac, f"β={b}", fontsize=8, color=INK)
    style_axes(ax, "Overlap |P| of target-candidate pairs", f"co-rated movies |P| (axis cut at 100; {100*np.mean(allp > 100):.1f}% of pairs above)", "number of pairs")
    ax = axes[1]
    for m in METHODS:
        sub = sweep[(sweep.setting == "val") & (sweep.method == m) & (sweep["mode"] == "discount")]
        ax.plot(range(5), sub.common_rmse, marker="o", markersize=7, linewidth=2, color=COLORS[m], label=METHOD_NAMES[m],
                markeredgecolor="white")
    ax.set_xticks(range(5)); ax.set_xticklabels(labels); ax.legend(frameon=False, fontsize=8)
    style_axes(ax, "Validation RMSE vs discount threshold β (k=10)", "β (none = no discount)", "RMSE")
    ax = axes[2]
    for m in METHODS:
        sub = rep_s[rep_s.method == m]
        ax.plot(range(1, 5), sub.mean_pct_replaced, marker="o", markersize=7, linewidth=2, color=COLORS[m],
                label=METHOD_NAMES[m], markeredgecolor="white")
    ax.set_xticks(range(1, 5)); ax.set_xticklabels([str(b) for b in BETAS]); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axes(ax, "Top-10 neighbours replaced by discounting", "β", "mean % of the 10 neighbours replaced")
    fig.tight_layout(); fig.savefig(RESULTS / "cs2_fig_beta_effects.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for m in METHODS:
        sub = sweep[(sweep.setting == "test") & (sweep.method == m) & (sweep["mode"] == "hard")]
        ax.plot(range(1, 5), sub.coverage_pct, marker="o", markersize=7, linewidth=2, color=COLORS[m],
                label=METHOD_NAMES[m], markeredgecolor="white")
    ax.set_xticks(range(1, 5)); ax.set_xticklabels([str(b) for b in BETAS]); ax.legend(frameon=False, fontsize=8, loc="lower left")
    style_axes(ax, "Coverage with a hard overlap cutoff", "β", "test coverage (%)")
    fig.tight_layout(); fig.savefig(RESULTS / "cs2_fig_hard_variant_coverage.png", dpi=200); plt.close(fig)
    print("CS2 done ->", RESULTS)


if __name__ == "__main__":
    main()
