"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 2 Part 1, Case study 3: Neighbourhood Size vs Prediction Quality
Author: kareem osama (222101196)

Needs results/section2_part1/best_config.json (written by user_based_discount.py).
Tasks covered:
  1-2  best configuration of each measure (beta chosen in CS2) repeated for k in {5,10,20,40};
       MAE, RMSE, coverage, neighbours actually used        -> cs3_k_sweep.csv
  3    users whose accuracy gets worse as k grows            -> cs3_users_worse_with_larger_k.csv
  4    do more neighbours always give more evidence?         -> cs3_evidence_by_k.csv, cs3_evidence_by_eligible_raters.csv
  5    recommended k (rule fixed in advance, VALIDATION data): smallest k whose validation RMSE is
       within 0.5% of the best validation RMSE over k.
Also writes the hand-off files for the other tracks (handoff_*).
Run:  python cs3_neighborhood_size.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ubcf import (COLORS, INK, K_TOP, KS, METHOD_NAMES, METHODS, RESULTS, Setting, item_neighbors,
                  load_data, run_config, score, style_axes, top_global)

TOLERANCE = 0.005      # k rule: smallest k within 0.5% of the best validation RMSE
WORSE_EPS = 1e-9


def main():
    cfg = json.loads((RESULTS / "best_config.json").read_text())
    beta = {m: cfg["per_method"][m]["beta"] for m in METHODS}
    d = load_data()
    tids = d["target_users"].user_id.tolist()
    S = Setting("test", d["train_full"], d["test"], tids)
    V = Setting("val", d["train_fit"], d["val"], tids)

    # ---- tasks 1-2: k sweep --------------------------------------------------------
    res, rows, predictions = {}, [], []
    for setting in (V, S):
        for m in METHODS:
            res[(setting.name, m)] = r = run_config(setting, m, beta[m], "discount", ks=KS)
            for k in KS:
                raw = r["raw"][k]
                predictions.append(setting.ev[["user_id", "item_id", "rating"]].assign(
                    setting=setting.name, method=m, beta=beta[m], k=k,
                    pred_raw=raw, pred_clipped=np.clip(raw, 1, 5), n_used=r["n_used"][k]))
                sc = score(setting.ev_r, raw)
                rows.append(dict(setting=setting.name, method=m, beta=beta[m], k=k, **sc,
                                 mean_neighbors_used=float(r["n_used"][k].mean()),
                                 pct_pairs_with_fewer_than_k_neighbors=100 * float((r["n_used"][k] < k).mean())))
    pd.concat(predictions).to_csv(RESULTS / "cs3_predictions.csv", index=False)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(RESULTS / "cs3_k_sweep.csv", index=False)
    print(sweep.round(4).to_string(index=False))

    # ---- task 5: choose k on validation (rule above) ---------------------------------
    chosen = {}
    for m in METHODS:
        v = sweep[(sweep.setting == "val") & (sweep.method == m)].sort_values("k")
        best_rmse = v.rmse.min()
        k_sel = int(v[v.rmse <= best_rmse * (1 + TOLERANCE)].k.min())
        chosen[m] = dict(k=k_sel, val_rmse=float(v[v.k == k_sel].rmse.iloc[0]), val_mae=float(v[v.k == k_sel].mae.iloc[0]),
                         val_best_rmse_any_k=float(best_rmse), val_best_k_any=int(v.loc[v.rmse.idxmin(), "k"]))
    overall = min(METHODS, key=lambda m: (chosen[m]["val_rmse"], chosen[m]["val_mae"]))
    cfg["k_rule"] = "smallest k in {5,10,20,40} whose validation RMSE is within 0.5% of the best validation RMSE"
    for m in METHODS:
        cfg["per_method"][m].update({"k": chosen[m]["k"], "val_rmse_at_chosen_k": chosen[m]["val_rmse"],
                                     "val_best_k_by_rmse_only": chosen[m]["val_best_k_any"]})
        t = sweep[(sweep.setting == "test") & (sweep.method == m) & (sweep.k == chosen[m]["k"])].iloc[0]
        cfg["per_method"][m].update({"test_mae": float(t.mae), "test_rmse": float(t.rmse), "test_coverage_pct": float(t.coverage_pct)})
    cfg["final_best_method"], cfg["final_best_beta"], cfg["final_best_k"] = overall, beta[overall], chosen[overall]["k"]
    (RESULTS / "best_config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2))

    # ---- task 3: users for whom larger k is worse -------------------------------------
    long = []
    for m in METHODS:
        r = res[("test", m)]
        for u in tids:
            msk = S.ev.user_id.to_numpy() == u
            row = dict(method=m, beta=beta[m], user_id=u, n_test=int(msk.sum()))
            for k in KS:
                row[f"mae_k{k}"] = score(S.ev_r[msk], r["raw"][k][msk])["mae"]
            long.append(row)
    pk = pd.DataFrame(long).merge(d["target_users"][["user_id", "activity"]], on="user_id")
    pk["worse_k5_to_k40"] = pk.mae_k40 > pk.mae_k5 + WORSE_EPS
    pk["worse_k10_to_k40"] = pk.mae_k40 > pk.mae_k10 + WORSE_EPS
    pk["strictly_increasing_mae"] = (pk.mae_k5 < pk.mae_k10 - WORSE_EPS) & (pk.mae_k10 < pk.mae_k20 - WORSE_EPS) & (pk.mae_k20 < pk.mae_k40 - WORSE_EPS)
    pk.to_csv(RESULTS / "cs3_per_user_mae_by_k.csv", index=False)
    pk[pk.worse_k5_to_k40 | pk.worse_k10_to_k40].to_csv(RESULTS / "cs3_users_worse_with_larger_k.csv", index=False)
    summ = pk.groupby("method").agg(users=("user_id", "count"), worse_5_to_40=("worse_k5_to_k40", "sum"),
                                    worse_10_to_40=("worse_k10_to_k40", "sum"),
                                    strictly_increasing=("strictly_increasing_mae", "sum")).reset_index()
    summ.to_csv(RESULTS / "cs3_users_worse_summary.csv", index=False)
    print(summ.to_string(index=False))

    # ---- task 4: does a larger k give more evidence for the target item? ----------------
    ev_rows, bin_rows = [], []
    for m in METHODS:
        r = res[("test", m)]
        w_cache = {}
        n_elig = np.zeros(len(S.ev), dtype=int)
        top_hit = {k: [] for k in KS}      # share of the user's global top-k that rated the item
        for j in range(len(S.ev)):
            u = S.ev_u[j]
            if u not in w_cache:
                w_cache[u] = S.weighted(m, u, beta[m])
            w, n = w_cache[u]
            n_elig[j] = len(item_neighbors(S.rm, w, n, S.ev_i[j], 10 ** 7)[0])
            lo, hi = S.rm.R_csc.indptr[S.ev_i[j]], S.rm.R_csc.indptr[S.ev_i[j] + 1]
            raters = S.rm.R_csc.indices[lo:hi]
            for k in KS:
                g = top_global(w, n, k)[0]
                top_hit[k].append(float(np.isin(g, raters).mean()) if len(g) else np.nan)
        for k in KS:
            nu = r["n_used"][k]
            ev_rows.append(dict(method=m, k=k, mean_neighbors_used=float(nu.mean()),
                                pct_pairs_with_fewer_than_k_neighbors=100 * float((nu < k).mean()),
                                mean_share_of_global_top_k_who_rated_item=float(np.nanmean(top_hit[k])),
                                pct_pairs_where_k_adds_nothing_vs_previous_k=(
                                    np.nan if k == KS[0] else 100 * float((nu == r["n_used"][KS[KS.index(k) - 1]]).mean()))))
        edges = [(0, 4), (5, 9), (10, 19), (20, 39), (40, 10 ** 9)]
        for lo_, hi_ in edges:
            sel = (n_elig >= lo_) & (n_elig <= hi_)
            if sel.sum() == 0:
                continue
            row = dict(method=m, eligible_raters=f"{lo_}-{hi_}" if hi_ < 10 ** 9 else f"{lo_}+", n_pairs=int(sel.sum()))
            for k in (5, 40):
                row[f"mae_k{k}"] = score(S.ev_r[sel], r["raw"][k][sel])["mae"]
            bin_rows.append(row)
        if m == "mcs":
            np.save(RESULTS / "_tmp_n_elig_mcs.npy", n_elig)
    pd.DataFrame(ev_rows).to_csv(RESULTS / "cs3_evidence_by_k.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(RESULTS / "cs3_evidence_by_eligible_raters.csv", index=False)
    (RESULTS / "_tmp_n_elig_mcs.npy").unlink()
    print(pd.DataFrame(ev_rows).round(3).to_string(index=False))
    print(pd.DataFrame(bin_rows).round(3).to_string(index=False))

    # ---- hand-off files for the other tracks -------------------------------------------
    def dump_predictions(m, fname):
        k = chosen[m]["k"]
        raw = res[("test", m)]["raw"][k]
        out = S.ev[["user_id", "item_id"]].copy()
        out["actual"] = S.ev_r
        out["pred_raw"] = raw
        out["pred_clipped"] = np.clip(raw, 1, 5)
        out["n_neighbors_used"] = res[("test", m)]["n_used"][k]
        out["method"], out["beta"], out["k"] = m, beta[m], k
        out.to_csv(RESULTS / fname, index=False)
    dump_predictions(overall, "handoff_best_user_based_predictions_test.csv")
    dump_predictions("mcs", "handoff_mcs_user_based_predictions_test.csv")
    rows = []
    for u in tids:
        w, n = S.weighted("mcs", S.t_row[u], beta["mcs"])
        raw_s = S.sim("mcs", S.t_row[u])[0]
        idx, s, nn = top_global(w, n, K_TOP)
        for rank, (v, ss, c) in enumerate(zip(idx, s, nn), 1):
            rows.append(dict(target_user=u, rank=rank, neighbor=int(S.rm.user_ids[v]), discounted_similarity=ss,
                             raw_similarity=raw_s[v], n_common=int(c), beta=beta["mcs"]))
    pd.DataFrame(rows).to_csv(RESULTS / "handoff_global_top10_mcs.csv", index=False)

    # ---- figures ------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, (key, title, ylab) in zip(axes, [("rmse", "RMSE vs k (solid = test, dotted = validation)", "RMSE"),
                                              ("mae", "MAE vs k (solid = test, dotted = validation)", "MAE"),
                                              ("mean_neighbors_used", "Neighbours actually used vs k (test)", "mean neighbours per prediction")]):
        for m in METHODS:
            for st, ls in (("test", "-"), ("val", ":")):
                if key == "mean_neighbors_used" and st == "val":
                    continue
                sub = sweep[(sweep.setting == st) & (sweep.method == m)].sort_values("k")
                ax.plot(range(4), sub[key], ls, marker="o", markersize=7, linewidth=2, color=COLORS[m],
                        markeredgecolor="white", label=METHOD_NAMES[m] if (key == "rmse" and st == "test") else None)
        ax.set_xticks(range(4)); ax.set_xticklabels(KS)
        style_axes(ax, title, "k (maximum neighbours)", ylab)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(RESULTS / "cs3_fig_k_effects.png", dpi=200); plt.close(fig)
    print("CS3 done ->", RESULTS)


if __name__ == "__main__":
    main()
