"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track B - Section 1 Part 2: Co-Rating Evidence and Similarity Reliability
Author: Mohamed AbuBakr Ali (222101295)

Question: is the number of common ratings enough evidence to trust a similarity?

Data  : dataset/processed/train_full.csv (80% training) and target_users.csv,
        produced by utils/data_prep.py (seed 425).
Output: results/section1_part2/

Conventions (agreed by the group)
---------------------------------
* I_u           = set of items user u rated in training.
* Co-rated set  = I_u ∩ I_v,   n_uv = |I_u ∩ I_v|.
* Raw cosine (Lecture 6/8), computed ONLY on co-rated items:
      cos(u,v) = Σ_{p in I_u∩I_v} r_up r_vp / ( sqrt(Σ_{p in I_u∩I_v} r_up²) * sqrt(Σ_{p in I_u∩I_v} r_vp²) )
* Jaccard:      J(u,v) = |I_u ∩ I_v| / |I_u ∪ I_v| = n_uv / (|I_u| + |I_v| - n_uv)
* Rating agreement on common items: mean absolute difference
      MAD(u,v) = (1/n_uv) Σ_{p in I_u∩I_v} |r_up - r_vp|      (0 = perfect agreement)
* Eligible candidate neighbour: n_uv >= 2. With n_uv = 0 cosine is undefined
  (0/0) and stays NaN; with n_uv = 1 cosine is ALWAYS exactly 1 (one positive
  number against another), so it carries no information.
* Overlap groups: low = 2..5 co-rated items, high = 50 or more.

Missing ratings are NEVER treated as zero ratings. Internally the matrix stores
0 in empty cells only as a placeholder; every sum is multiplied by the boolean
"both users rated this item" mask, so empty cells never enter a formula.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "utils"))
from metrics import pearson as correlation

DATA = ROOT / "dataset" / "processed"
OUT = ROOT / "results" / "section1_part2"

MIN_COMMON = 2        # eligible candidate neighbour
LOW_MAX = 5           # low overlap: 2..5 co-rated items
HIGH_MIN = 50         # high overlap: >= 50 co-rated items
HIGH_COSINE = 0.95    # "high raw cosine"
AGREE_MAD = 0.5       # "high agreement": mean |difference| <= 0.5 stars
LOW_JACCARD = 0.05    # "low overlap relative to full histories"

C_LOW, C_HIGH, C_OTHER, C_INK = "#f47230", "#257de0", "#bdbdbd", "#333333"


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def load_data():
    train = pd.read_csv(DATA / "train_full.csv")
    targets = pd.read_csv(DATA / "target_users.csv")
    return train, targets


def build_matrix(train):
    """Dense user x item matrix R (0 = placeholder for missing) and mask B.

    B[u, p] is True exactly when user u rated item p in training.
    """
    users = np.sort(train.user_id.unique())
    items = np.sort(train.item_id.unique())
    u_pos = {u: k for k, u in enumerate(users)}
    i_pos = {i: k for k, i in enumerate(items)}

    R = np.zeros((len(users), len(items)), dtype=np.float64)
    rows = train.user_id.map(u_pos).to_numpy()
    cols = train.item_id.map(i_pos).to_numpy()
    R[rows, cols] = train.rating.to_numpy()
    B = R > 0
    return R, B, users, items, u_pos


# ----------------------------------------------------------------------------
# 2. Reference (slow, loop) versions - easy to read and to check by hand
# ----------------------------------------------------------------------------
def raw_cosine_loop(ratings_u, ratings_v):
    """ratings_u, ratings_v: dict {item: rating}. Returns (cosine, n_common).

    Cosine is None (undefined) when there are no co-rated items.
    """
    common = set(ratings_u) & set(ratings_v)
    if len(common) == 0:
        return None, 0
    dot = sum(ratings_u[p] * ratings_v[p] for p in common)
    norm_u = sum(ratings_u[p] ** 2 for p in common) ** 0.5
    norm_v = sum(ratings_v[p] ** 2 for p in common) ** 0.5
    return dot / (norm_u * norm_v), len(common)


def jaccard_loop(ratings_u, ratings_v):
    a, b = set(ratings_u), set(ratings_v)
    return len(a & b) / len(a | b)


# ----------------------------------------------------------------------------
# 3. Fast version: one target user against ALL users at once
# ----------------------------------------------------------------------------
def pair_statistics(t, R, B, n_rated):
    """Same formulas as the loop versions, for target row t vs every row v.

    common[v] = Σ_p B[t,p] B[v,p]                     -> |I_t ∩ I_v|
    dot[v]    = Σ_p R[t,p] R[v,p]                     (non-zero only if both rated)
    nt[v]     = Σ_p B[v,p] R[t,p]²                    -> target's norm² on common items
    nv[v]     = Σ_p B[t,p] R[v,p]²                    -> neighbour's norm² on common items
    """
    both = B & B[t]                                   # co-rated mask, one row per user
    common = both.sum(axis=1)
    dot = R @ R[t]
    nt = B.astype(np.float64) @ (R[t] ** 2)
    nv = (R ** 2) @ B[t].astype(np.float64)

    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.where(common > 0, dot / np.sqrt(nt * nv), np.nan)
        jaccard = common / (n_rated[t] + n_rated - common)
        mad = np.where(common > 0,
                       (np.abs(R - R[t]) * both).sum(axis=1) / common, np.nan)
    return common, cosine, jaccard, mad


def all_target_pairs(R, B, users, u_pos, targets):
    n_rated = B.sum(axis=1)
    frames = []
    for row in targets.itertuples():
        t = u_pos[row.user_id]
        common, cosine, jaccard, mad = pair_statistics(t, R, B, n_rated)
        df = pd.DataFrame({
            "target_user": row.user_id, "activity": row.activity,
            "neighbor": users, "n_common": common,
            "n_target": n_rated[t], "n_neighbor": n_rated,
            "raw_cosine": cosine, "jaccard": jaccard, "mad_common": mad,
        })
        frames.append(df[df.neighbor != row.user_id])   # a user is not their own neighbour
    pairs = pd.concat(frames, ignore_index=True)
    pairs["overlap_group"] = np.select(
        [pairs.n_common < MIN_COMMON, pairs.n_common <= LOW_MAX, pairs.n_common >= HIGH_MIN],
        ["not_eligible", "low", "high"], default="medium")
    return pairs


# ----------------------------------------------------------------------------
# 4. Analyses for tasks T2 - T7 and Q1.6
# ----------------------------------------------------------------------------
def overlap_summary(eligible):
    bins = [2, 6, 11, 21, 51, 101, 10_000]
    labels = ["2-5", "6-10", "11-20", "21-50", "51-100", ">100"]
    g = eligible.assign(bin=pd.cut(eligible.n_common, bins=bins, labels=labels, right=False))
    out = g.groupby("bin", observed=True).agg(
        pairs=("raw_cosine", "size"),
        mean_cosine=("raw_cosine", "mean"),
        median_cosine=("raw_cosine", "median"),
        share_cosine_ge_095=("raw_cosine", lambda s: (s >= HIGH_COSINE).mean()),
        share_cosine_eq_1=("raw_cosine", lambda s: (s > 1 - 1e-12).mean()),
        mean_jaccard=("jaccard", "mean"),
        mean_mad=("mad_common", "mean"),
    ).reset_index()
    return out


def pick_low_overlap_high_cosine(eligible, n=10):
    """T2: highest cosine among low-overlap pairs, at most one pair per target."""
    low = eligible[(eligible.overlap_group == "low") & (eligible.raw_cosine >= HIGH_COSINE)]
    low = low.sort_values(["raw_cosine", "jaccard", "target_user", "neighbor"], ascending=[False, True, True, True])
    return low.drop_duplicates("target_user").head(n)


def pick_high_overlap_same_targets(eligible, targets_used):
    """T3: for the same targets, the neighbour with the LARGEST overlap."""
    sub = eligible[eligible.target_user.isin(targets_used)]
    return sub.sort_values(["n_common", "target_user", "neighbor"], ascending=[False, True, True]).drop_duplicates("target_user")


def cosine_jaccard_relation(eligible):
    """T6: do high cosine and high Jaccard occur together?"""
    cos, jac = eligible.raw_cosine, eligible.jaccard
    pearson = correlation(cos, jac)
    spearman = correlation(cos.rank(), jac.rank())
    cos_hi = cos >= cos.quantile(0.90)
    jac_hi = jac >= jac.quantile(0.90)
    table = pd.crosstab(cos_hi.rename("cosine_top10pct"), jac_hi.rename("jaccard_top10pct"))
    summary = pd.DataFrame({
        "statistic": ["pearson_r(cosine, jaccard)", "spearman_rho(cosine, jaccard)",
                      "cosine 90th percentile", "jaccard 90th percentile",
                      "P(jaccard top10% | cosine top10%)",
                      "pairs with cosine >= 0.95 and jaccard <= 0.05"],
        "value": [pearson, spearman, cos.quantile(0.90), jac.quantile(0.90),
                  (cos_hi & jac_hi).sum() / cos_hi.sum(),
                  int(((cos >= HIGH_COSINE) & (jac <= LOW_JACCARD)).sum())],
    })
    return summary, table


def pick_agreement_low_overlap(eligible, n=10):
    """T7: agree closely on common items (MAD <= 0.5, n_common >= 5) while the
    common items are a tiny part of their histories (Jaccard <= 0.05)."""
    cand = eligible[(eligible.n_common >= 5) & (eligible.mad_common <= AGREE_MAD)
                    & (eligible.jaccard <= LOW_JACCARD)]
    cand = cand.sort_values(["mad_common", "jaccard", "target_user", "neighbor"]).drop_duplicates("target_user")
    return cand.head(n), len(eligible[(eligible.n_common >= 5) & (eligible.mad_common <= AGREE_MAD)
                                      & (eligible.jaccard <= LOW_JACCARD)])


def pair_ratings_table(train, u, v):
    """Side-by-side ratings of u and v on their co-rated items (for the report)."""
    a = train[train.user_id == u][["item_id", "rating", "timestamp"]]
    b = train[train.user_id == v][["item_id", "rating"]]
    m = a.merge(b, on="item_id", suffixes=("_u", "_v")).sort_values(["timestamp", "item_id"])
    return m.assign(user_u=u, user_v=v)[["user_u", "user_v", "item_id", "rating_u", "rating_v", "timestamp"]]


def growing_overlap_curve(train, u, v):
    """Q1.6: add co-rated items one at a time (in the target's rating order)
    and recompute raw cosine after each addition."""
    m = pair_ratings_table(train, u, v)
    a, b = m.rating_u.to_numpy(float), m.rating_v.to_numpy(float)
    n = np.arange(1, len(a) + 1)
    cos = np.cumsum(a * b) / np.sqrt(np.cumsum(a ** 2) * np.cumsum(b ** 2))
    return pd.DataFrame({"n_common_used": n, "raw_cosine": cos})


# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)


def plot_cosine_vs_overlap(eligible, summary, path):
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    groups = [("medium", C_OTHER, "Medium overlap (6-49)"),
              ("low", C_LOW, f"Low overlap (2-{LOW_MAX})"),
              ("high", C_HIGH, f"High overlap (>= {HIGH_MIN})")]
    for g, color, label in groups:
        d = eligible[eligible.overlap_group == g]
        ax.scatter(d.n_common, d.raw_cosine, s=8, alpha=0.35, color=color,
                   edgecolors="none", label=f"{label}, n={len(d):,}")
    centers = [3.5, 8, 15.5, 35, 75, 200]
    ax.plot(centers, summary.median_cosine, color=C_INK, linewidth=2, marker="o",
            markersize=5, label="Median cosine per overlap bin")
    ax.set_xscale("log")
    ax.set_xlabel("Number of co-rated items |I_u ∩ I_v| (log scale)")
    ax.set_ylabel("Raw cosine similarity (co-rated items only)")
    ax.set_title("Raw cosine vs. co-rating overlap: 30 target users vs. all candidates (ML-1M train)")
    ax.legend(loc="lower right", frameon=False, fontsize=8, markerscale=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cosine_vs_jaccard(eligible, path):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.scatter(eligible.jaccard, eligible.raw_cosine, s=6, alpha=0.25,
               color=C_HIGH, edgecolors="none")
    ax.set_xlabel("Jaccard similarity |I_u ∩ I_v| / |I_u ∪ I_v|")
    ax.set_ylabel("Raw cosine similarity")
    ax.set_title("High cosine does not imply high Jaccard (eligible pairs, n_common >= 2)")
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_growing_overlap(curve, u, v, path):
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(curve.n_common_used, curve.raw_cosine, color=C_HIGH, linewidth=2)
    ax.set_xlabel("Number of co-rated items used (added in the target's rating order)")
    ax.set_ylabel("Raw cosine similarity")
    ax.set_title(f"More co-rated items does not always raise cosine (users {u} and {v})")
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, targets = load_data()
    R, B, users, items, u_pos = build_matrix(train)

    # T1: co-rating counts (plus cosine, Jaccard, MAD) for every target/candidate pair
    pairs = all_target_pairs(R, B, users, u_pos, targets)
    pairs.to_csv(OUT / "T1_all_target_pairs.csv", index=False)
    eligible = pairs[pairs.n_common >= MIN_COMMON].copy()

    per_target = pairs.groupby(["target_user", "activity"]).agg(
        n_train=("n_target", "first"),
        candidates_with_any_overlap=("n_common", lambda s: (s >= 1).sum()),
        eligible_candidates=("n_common", lambda s: (s >= MIN_COMMON).sum()),
        mean_common=("n_common", "mean"), max_common=("n_common", "max"),
        low_overlap_pairs=("overlap_group", lambda s: (s == "low").sum()),
        high_overlap_pairs=("overlap_group", lambda s: (s == "high").sum()),
    ).reset_index().sort_values(["n_train", "target_user"])
    per_target.to_csv(OUT / "T1_per_target_summary.csv", index=False)

    dist = pairs.n_common.describe(percentiles=[.1, .25, .5, .75, .9, .99]).to_frame("n_common")
    dist.loc["share_n_common_eq_1"] = (pairs.n_common == 1).mean()
    dist.loc["share_n_common_eq_0"] = (pairs.n_common == 0).mean()
    dist.to_csv(OUT / "T1_overlap_distribution.csv")

    summary = overlap_summary(eligible)
    summary.to_csv(OUT / "T5_cosine_by_overlap_bin.csv", index=False)

    # T2 / T3 / T4: counterexamples with Jaccard
    t2 = pick_low_overlap_high_cosine(eligible)
    t2.to_csv(OUT / "T2_low_overlap_high_cosine.csv", index=False)
    high = eligible[eligible.n_common >= HIGH_MIN]
    paired = t2[t2.target_user.isin(high.target_user)].head(5)
    if len(paired) < 5:
        raise ValueError("Need five targets with both low and high overlap")
    t3 = pick_high_overlap_same_targets(high, paired.target_user)
    t3.to_csv(OUT / "T3_high_overlap_same_targets.csv", index=False)
    comparison = paired.merge(t3, on="target_user", suffixes=("_low", "_high"))
    comparison[["target_user", "neighbor_low", "n_common_low", "raw_cosine_low", "jaccard_low",
                "neighbor_high", "n_common_high", "raw_cosine_high", "jaccard_high"]] \
        .to_csv(OUT / "T4_low_vs_high_overlap_comparison.csv", index=False)

    details = pd.concat([pair_ratings_table(train, r.target_user, r.neighbor)
                         for r in paired.itertuples()])
    details.to_csv(OUT / "T2_counterexample_ratings.csv", index=False)

    # T5: scatter plot
    plot_cosine_vs_overlap(eligible, summary, OUT / "T5_cosine_vs_corated.png")

    # T6: cosine vs Jaccard
    rel, table = cosine_jaccard_relation(eligible)
    rel.to_csv(OUT / "T6_cosine_jaccard_relation.csv", index=False)
    table.to_csv(OUT / "T6_top10pct_crosstab.csv")
    plot_cosine_vs_jaccard(eligible, OUT / "T6_cosine_vs_jaccard.png")

    # T7: high agreement, low relative overlap
    t7, t7_count = pick_agreement_low_overlap(eligible)
    t7.to_csv(OUT / "T7_high_agreement_low_overlap.csv", index=False)
    pd.DataFrame({"statistic": [f"pairs with n_common >= 5, MAD <= {AGREE_MAD}, Jaccard <= {LOW_JACCARD}"],
                  "value": [t7_count]}).to_csv(OUT / "T7_count.csv", index=False)

    # Q1.6: counterexample - growing overlap, falling cosine
    u, v = int(t3.iloc[0].target_user), int(t3.iloc[0].neighbor)
    curve = growing_overlap_curve(train, u, v)
    curve.to_csv(OUT / "Q16_growing_overlap_curve.csv", index=False)
    plot_growing_overlap(curve, u, v, OUT / "Q16_growing_overlap_curve.png")

    # Self-check: the fast version must equal the slow loop version
    ru = dict(train[train.user_id == u][["item_id", "rating"]].values)
    rv = dict(train[train.user_id == v][["item_id", "rating"]].values)
    loop_cos, loop_n = raw_cosine_loop(ru, rv)
    fast = pairs[(pairs.target_user == u) & (pairs.neighbor == v)].iloc[0]
    assert loop_n == fast.n_common and abs(loop_cos - fast.raw_cosine) < 1e-12
    assert abs(jaccard_loop(ru, rv) - fast.jaccard) < 1e-12

    # Console summary
    pd.set_option("display.width", 200)
    print("Pairs:", len(pairs), "| eligible (n_common>=2):", len(eligible))
    print(dist.T.round(3).to_string())
    print("\nCosine by overlap bin:\n", summary.round(3).to_string(index=False))
    print("\nT4 comparison:\n", comparison[["target_user", "neighbor_low", "n_common_low",
          "raw_cosine_low", "jaccard_low", "neighbor_high", "n_common_high",
          "raw_cosine_high", "jaccard_high"]].round(3).to_string(index=False))
    print("\nT6:\n", rel.round(3).to_string(index=False), "\n", table)
    print(f"\nT7: {t7_count} pairs qualify; examples:\n",
          t7[["target_user", "neighbor", "n_common", "n_target", "n_neighbor",
              "raw_cosine", "jaccard", "mad_common"]].round(3).to_string(index=False))
    print(f"\nQ1.6 pair {u}-{v}: cosine after 2 items {curve.raw_cosine.iloc[1]:.4f}, "
          f"max {curve.raw_cosine.max():.4f} at n={curve.raw_cosine.idxmax() + 1}, "
          f"final {curve.raw_cosine.iloc[-1]:.4f} at n={len(curve)}")
    print("Self-check passed: fast version == loop version.")


if __name__ == "__main__":
    main()
