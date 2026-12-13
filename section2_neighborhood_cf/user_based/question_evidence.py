"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 2 Part 1: numerical evidence for questions Q2.1 - Q2.8
Author: kareem osama (222101196)

Collects the data-backed (and small constructed) examples used to answer the questions.
(Q2.8 is worded identically to Q2.4 in the specification; both use the same evidence.)
Needs the outputs of cs1, user_based_discount and cs3.  Run:  python question_evidence.py
Output -> results/section2_part1/q2_evidence.md (+ q2_*.csv)
"""
import json

import numpy as np
import pandas as pd

from ubcf import (METHODS, RESULTS, Setting, item_neighbors, load_data, predict_value, run_config,
                  top_global)


def vec(by_user, u, v):
    P = sorted(set(by_user[u]) & set(by_user[v]))
    return P, [by_user[u][i] for i in P], [by_user[v][i] for i in P]


def main():
    d = load_data()
    tids = d["target_users"].user_id.tolist()
    S = Setting("test", d["train_full"], d["test"], tids)
    by_user = {u: dict(zip(g.item_id, g.rating)) for u, g in d["train_full"].groupby("user_id")}
    cfg = json.loads((RESULTS / "best_config.json").read_text())
    md = ["# Evidence for Q2.1 - Q2.8 (all numbers produced by question_evidence.py / earlier scripts)", ""]

    # ------------------------------------------------------------------ Q2.1
    found, counts = [], {2: 0, 5: 0, 10: 0}
    for u in tids:
        r = S.t_row[u]
        c, n = S.sim("cosine", r); p, _ = S.sim("pcc", r)
        with np.errstate(invalid="ignore"):
            hit = (c >= 0.95) & (p <= -0.5)
        for nmin in counts:
            counts[nmin] += int((hit & (n >= nmin)).sum())
        for v in np.flatnonzero(hit & (n >= 6)):
            found.append((p[v], u, int(S.rm.user_ids[v]), c[v], int(n[v])))
    found.sort()
    md += ["## Q2.1  raw cosine near +1 but Pearson strongly negative",
           f"Target-candidate pairs (30 targets x all users, train_full) with cosine >= 0.95 AND Pearson <= -0.5: "
           f"{counts[2]} pairs with |P|>=2, {counts[5]} with |P|>=5, {counts[10]} with |P|>=10.", ""]
    for p, u, v, c, n in found[:3]:
        P, a, b = vec(by_user, u, v)
        md += [f"- target {u}, candidate {v}: |P|={n}, cosine={c:.4f}, Pearson={p:.4f}",
               f"  - target ratings on co-rated movies: {a}", f"  - candidate ratings:               {b}"]
    ca, cb = [5, 4, 5, 4], [4, 5, 4, 5]
    dotp = sum(x * y for x, y in zip(ca, cb)); na = sum(x * x for x in ca)
    md += ["", f"Constructed example: u={ca}, v={cb}: cosine = {dotp}/{na} = {dotp/na:.4f}; centred on the common means "
               f"(4.5 and 4.5): deviations (+.5,-.5,+.5,-.5) and (-.5,+.5,-.5,+.5) -> Pearson = -1.", ""]
    pd.DataFrame(found, columns=["pearson", "target", "candidate", "cosine", "n_common"]).to_csv(RESULTS / "q2_1_pairs.csv", index=False)

    # ------------------------------------------------------------------ Q2.2
    pu = pd.read_csv(RESULTS / "cs1_per_user_mae.csv")
    st = d["train_full"].groupby("user_id").rating.agg(user_mean="mean", user_std="std")
    pu = pu.merge(st, left_on="user_id", right_index=True)
    pu["cosine_beats_mcs"] = pu.mae_cosine < pu.mae_mcs
    pu["cosine_beats_pcc"] = pu.mae_cosine < pu.mae_pcc
    pu.to_csv(RESULTS / "q2_2_per_user_comparison.csv", index=False)
    preds = pd.read_csv(RESULTS / "cs1_predictions_test.csv")
    e = {m: (preds.actual - preds[f"pred_{m}_raw"].clip(1, 5)).abs() for m in METHODS}
    md += ["## Q2.2  does mean-centering always improve accuracy?",
           f"Per-pair test errors (k=10, no discount): MCS has the smaller error on {100*(e['mcs']<e['cosine']).mean():.1f}% of pairs, "
           f"raw cosine on {100*(e['cosine']<e['mcs']).mean():.1f}%.",
           f"Per-user MAE: raw cosine beats MCS for {int(pu.cosine_beats_mcs.sum())} of 30 target users, "
           f"beats Pearson for {int(pu.cosine_beats_pcc.sum())} of 30.", "",
           "Users where raw cosine has the LOWER MAE than MCS:", "",
           "| user | activity | n_test | MAE cosine | MAE MCS | user mean | user std |", "|---|---|---|---|---|---|---|"]
    for _, r in pu[pu.cosine_beats_mcs].iterrows():
        md.append(f"| {int(r.user_id)} | {r.activity} | {int(r.n_test)} | {r.mae_cosine:.3f} | {r.mae_mcs:.3f} | {r.user_mean:.2f} | {r.user_std:.2f} |")
    by_act = pu.groupby("activity").cosine_beats_mcs.agg(["sum", "count"])
    md += ["", "Users where raw cosine beats MCS, by activity group: " +
           ", ".join(f"{a}: {int(r['sum'])}/{int(r['count'])}" for a, r in by_act.iterrows()) + "."]
    md += ["", f"Mean user rating std: users where cosine wins {pu[pu.cosine_beats_mcs].user_std.mean():.3f} vs others "
               f"{pu[~pu.cosine_beats_mcs].user_std.mean():.3f}; mean user average: {pu[pu.cosine_beats_mcs].user_mean.mean():.3f} vs "
               f"{pu[~pu.cosine_beats_mcs].user_mean.mean():.3f}.", ""]

    # ------------------------------------------------------------------ Q2.3
    same_pred, total, reasons = [], 0, {"single neighbour": 0, "identical neighbour deviations": 0, "other": 0}
    diffs = []
    w_m = {u: S.weighted("mcs", S.t_row[u]) for u in tids}
    w_p = {u: S.weighted("pcc", S.t_row[u]) for u in tids}
    for j in range(len(S.ev)):
        u, i = S.ev_u[j], S.ev_i[j]
        a = item_neighbors(S.rm, *w_m[S.ev.user_id[j]], i, 10)
        b = item_neighbors(S.rm, *w_p[S.ev.user_id[j]], i, 10)
        if list(a[0]) == list(b[0]):
            continue                                            # identical ranking: not the case asked about
        total += 1
        pa, pb = predict_value(S.rm, "mcs", u, *a, 10), predict_value(S.rm, "pcc", u, *b, 10)
        diffs.append(abs(pa - pb))
        if abs(pa - pb) < 1e-9:
            dev = a[2] - S.rm.mean[a[0]]
            why = ("single neighbour" if len(a[0]) == 1 else
                   "identical neighbour deviations" if np.ptp(dev) < 1e-12 and set(a[0]) == set(b[0]) else "other")
            reasons[why] += 1
            same_pred.append((int(S.ev.user_id[j]), int(S.ev.item_id[j]), pa, why))
    md += ["## Q2.3  different neighbour ranking, same predicted rating?",
           f"MCS vs Pearson (k=10, no discount): in {total} of {len(S.ev)} test pairs the neighbour lists differ in members or order; "
           f"in {len(same_pred)} of them the two predictions are identical (|difference| < 1e-9). Reasons: {reasons}."]
    diffs = np.array(diffs)
    md.append(f"Absolute prediction difference MCS vs Pearson over these pairs: median {np.median(diffs):.3f}, "
              f"{100*np.mean(diffs < 0.05):.1f}% below 0.05, {100*np.mean(diffs < 0.10):.1f}% below 0.10, max {diffs.max():.3f}. "
              "So exact equality is a mathematical possibility, not an event seen in this data; practically unchanged predictions are common.")
    for t in same_pred[:3]:
        md.append(f"- user {t[0]}, movie {t[1]}: both predict {t[2]:.4f} ({t[3]})")
    md += ["", "Constructed example: target mean 3.0. Two neighbours both rated the item 1.0 above their own mean (deviation +1). "
               "Weights (0.9, 0.2) or (0.3, 0.8) give pred = 3 + (0.9*1+0.2*1)/(0.9+0.2) = 4 and 3 + (0.3+0.8)/(1.1) = 4: "
               "the weights change, the ranking of the two neighbours reverses, the prediction does not. A single neighbour gives "
               "pred = mean_u + (r_vi - mean_v) for any positive similarity (weight cancels).", ""]

    # ------------------------------------------------------------------ Q2.4 / Q2.8
    neg = pd.read_csv(RESULTS / "cs2_negative_similarity.csv")
    md += ["## Q2.4 / Q2.8  discounting a negative similarity",
           "DS = sim * min(|P|,beta)/beta with 0 < DF <= 1 never changes the sign: " +
           f"sign flips observed = {int(neg.sign_flips_after_discount.sum())}. For sim<0 it moves the NUMBER up toward 0 (e.g. -0.8 with |P|=4, beta=10 -> -0.32) "
           "while reducing |sim|.", "", neg.round(3).T.to_string(), ""]
    ex = pd.read_csv(RESULTS / "cs2_negative_example.csv")
    md += ["Example from the data (Pearson, strongest negative with small overlap):", ex.round(4).to_string(index=False), ""]
    # real reversal among negative similarities
    rev = None
    for u in tids:
        s, n = S.sim("pcc", S.t_row[u])
        with np.errstate(invalid="ignore"):
            neg_idx = np.flatnonzero(s < 0)
        if len(neg_idx) < 2:
            continue
        a_idx = neg_idx[(n[neg_idx] <= 4) & (s[neg_idx] <= -0.9)]
        b_idx = neg_idx[(n[neg_idx] >= 20) & (s[neg_idx] < -0.4)]
        if len(a_idx) and len(b_idx):
            a, b = a_idx[0], b_idx[0]
            if s[a] < s[b]:                                   # a is "more negative" before
                rev = (u, int(S.rm.user_ids[a]), s[a], int(n[a]), int(S.rm.user_ids[b]), s[b], int(n[b])); break
    if rev:
        u, a, sa, na_, b, sb, nb = rev
        md += [f"Ranking effect (target {u}): candidate {a} has Pearson {sa:.3f} (|P|={na_}), candidate {b} has {sb:.3f} (|P|={nb}). "
               f"Before discounting {a} is the MORE negative one; with beta=20 the values become {sa*min(na_,20)/20:.3f} and {sb*min(nb,20)/20:.3f}, "
               f"so the order reverses. Because only positive similarities are selected as neighbours, this changes which users count as "
               f"'most dissimilar' but never puts a negatively similar user into a neighbourhood.", ""]

    # ------------------------------------------------------------------ Q2.5
    sw = pd.read_csv(RESULTS / "cs2_beta_sweep.csv")
    cov = sw[(sw.setting == "test")].pivot_table(index=["method", "mode"], columns="beta", values="coverage_pct")
    md += ["## Q2.5  can a larger beta reduce coverage?",
           "Test coverage (%) by beta. mode=discount is the assignment's DS = sim*DF (primary); mode=hard is a supplementary variant "
           "that drops neighbours with |P| < beta:", "", cov.round(2).to_string(), ""]

    # ------------------------------------------------------------------ Q2.6
    md += ["## Q2.6  does the optimal beta differ between measures?",
           "Validation and test RMSE (identical pairs, k=10) by beta; the validation optimum is the selected beta:", ""]
    t = sw[(sw["mode"] == "discount") & (sw.beta != "none")]
    piv = t.pivot_table(index=["setting", "method"], columns="beta", values="common_rmse")
    md += [piv.round(4).to_string(), ""]
    for st in ("val", "test"):
        b = {m: int(piv.loc[(st, m)].astype(float).idxmin()) for m in METHODS}
        md.append(f"Best beta by {st} RMSE: {b}")
    md.append("")

    # ------------------------------------------------------------------ Q2.7
    best = None
    for j in range(len(S.ev)):
        u = int(S.ev.user_id[j]); r_u = S.ev_u[j]; i = S.ev_i[j]
        w0, n0 = S.weighted("mcs", r_u); w1, n1 = S.weighted("mcs", r_u, 20)
        A = item_neighbors(S.rm, w0, n0, i, 10); B = item_neighbors(S.rm, w1, n1, i, 10)
        wa = dict(zip(A[0], A[1] / A[1].sum())); wb = dict(zip(B[0], B[1] / B[1].sum()))
        for v in B[0]:
            for v0 in A[0]:
                if w0[v] < w0[v0] and w1[v] > w1[v0] and v in wa:
                    gain = wb[v] - wa[v]
                    if best is None or gain > best[0]:
                        best = (gain, u, int(S.ev.item_id[j]), int(S.rm.user_ids[v]), w0[v], int(n0[v]), w1[v], wa[v], wb[v],
                                int(S.rm.user_ids[v0]), w0[v0], int(n0[v0]), w1[v0])
    if best:
        g, u, i, v, s0, n_, s1, w_a, w_b, v0, t0, tn, t1 = best
        md += ["## Q2.7  a lower-similarity neighbour becoming more influential after discounting",
               f"Real example (MCS, beta=20, target {u}, movie {i}): neighbour {v} has similarity {s0:.3f} with |P|={n_}; neighbour {v0} "
               f"has the HIGHER similarity {t0:.3f} but only |P|={tn}. After discounting: {v} -> {s1:.3f}, {v0} -> {t1:.3f}, so {v} now ranks above {v0}. "
               f"Influence (weight share sim/sum sim among the 10 neighbours) of neighbour {v}: {w_a:.3f} before -> {w_b:.3f} after.", "",
               "Constructed: A: sim 0.90, |P|=3; B: sim 0.60, |P|=40; beta=20 -> DS(A)=0.90*3/20=0.135, DS(B)=0.60*1=0.60. "
               "A had 60% of the weight (0.9/1.5) before, 18% (0.135/0.735) after; B went from 40% to 82%.", ""]
    (RESULTS / "q2_evidence.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
