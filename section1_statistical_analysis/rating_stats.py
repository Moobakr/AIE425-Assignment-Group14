"""
AIE425 Intelligent Recommender Systems - Fall Semester 26/27
Assignment 1 - Section 1, Part 1: Rating Distribution and User Behavior
Track A owner: Mohamed Waleed (ID 222101448) - Group 14

Input  : the group's shared training file dataset/processed/train_full.csv
         (80% of the cleaned ratings, made by utils/data_prep.py). Group
         convention (README): all Section 1 statistics use train_full only, so
         nothing from the held-out test set leaks into the analysis and the
         user statistics match the K-means features of Section 3.
Output : results/section1_part1/  (CSV tables, PNG figures, summary.json)

Run from the repo root in VS Code:
    python section1_statistical_analysis/rating_stats.py

Tasks covered (spec 6.1, Part 1):
    T1 per-user / per-item counts and means, global rating distribution
    T2 density and sparsity
    T3 rating frequency plot + shape (J / U / other)
    T4 share of ratings received by the top 10% most-rated items
    T5 strict / moderate / generous raters (explicit rule)
    T6 proportion and activity of each rater class
    T7 activity versus average rating (scatter + correlation)
    T8 three users with nearly identical means but different histories
    Evidence for Q1.1 (user-mean spread), Q1.2 (same mean, opposite taste),
    Q1.3 (5.0 from 2 users vs 4.3 from 500 users)
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")              # save figures to files, no window needed
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent       # relative paths only
SHARED = REPO_ROOT / "dataset" / "processed"
OUT_DIR = REPO_ROOT / "results" / "section1_part1"

CLASS_WIDTH = 0.5        # T5: strict/generous = more than 0.5 std of user means below/above their mean
SAME_MEAN_TOL = 0.02     # T8 / Q1.2: "nearly identical" average = within +/- 0.02 stars
MIN_CORATED = 10         # Q1.2: minimum common items before we trust a Pearson value

# Figure colours (one hue for data, grey inks for text and grid)
BLUE, INK, INK2, GRID, ORANGE = "#257de0", "#191919", "#666666", "#e7e7e7", "#f47230"
plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10,
})


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_training_data():
    """Shared training ratings (train_full.csv, seed 425).
    To describe the whole dataset instead, concatenate test.csv as well:
        pd.concat([train_full, pd.read_csv(SHARED / "test.csv")], ignore_index=True)"""
    return pd.read_csv(SHARED / "train_full.csv")


# ---------------------------------------------------------------------------
# Small maths helpers (written by hand, no ready-made similarity functions)
# ---------------------------------------------------------------------------
def pearson(x, y):
    """Pearson correlation of two equal-length arrays.
    r = sum((x-mx)(y-my)) / sqrt(sum((x-mx)^2) * sum((y-my)^2))
    Returns NaN (undefined) if either array has zero variance."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - x.mean(), y - y.mean()
    denom = np.sqrt((dx ** 2).sum() * (dy ** 2).sum())
    return np.nan if denom == 0 else float((dx * dy).sum() / denom)


def raw_cosine(x, y):
    """Raw (uncentred) cosine: x.y / (|x| |y|)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    denom = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return np.nan if denom == 0 else float((x * y).sum() / denom)


# ---------------------------------------------------------------------------
# T1 - per-user, per-item and global statistics
# ---------------------------------------------------------------------------
def user_statistics(df):
    """n_u, mean r_bar_u and population std s_u (ddof=0) for every user."""
    return df.groupby("user_id")["rating"].agg(
        n_ratings="count",
        mean_rating="mean",
        std_rating=lambda r: r.std(ddof=0),
    ).reset_index()


def item_statistics(df):
    """Number of ratings, mean and population std for every item."""
    return df.groupby("item_id")["rating"].agg(
        n_ratings="count",
        mean_rating="mean",
        std_rating=lambda r: r.std(ddof=0),
    ).reset_index()


def global_distribution(df):
    """Count and percentage of each rating value 1..5."""
    counts = df["rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    dist = pd.DataFrame({"rating": counts.index, "count": counts.values})
    dist["percent"] = dist["count"] / dist["count"].sum() * 100
    return dist


# ---------------------------------------------------------------------------
# T2 - density and sparsity
# ---------------------------------------------------------------------------
def density_sparsity(df):
    """Density = N_r / (m*n) * 100,  Sparsity = 100 - Density."""
    m, n, n_r = df["user_id"].nunique(), df["item_id"].nunique(), len(df)
    density = n_r / (m * n) * 100
    return {"m_users": m, "n_items": n, "N_r_observed": n_r,
            "possible_cells_m_x_n": m * n,
            "density_pct": density, "sparsity_pct": 100 - density,
            "global_mean_rating": float(df["rating"].mean())}


# ---------------------------------------------------------------------------
# T3 - distribution shape
# ---------------------------------------------------------------------------
def classify_shape(dist):
    """Simple, stated rule on the percentage of each star value p1..p5:
       U-shaped : both ends (1 and 5) are larger than the middle (3)
       J-shaped : the peak is at 4 or 5 AND 1-star is larger than 2-star
                  (the small spike at the low end, Lecture 4)
       otherwise: describe by the position of the peak (skew)."""
    p = dict(zip(dist["rating"], dist["percent"]))
    peak = max(p, key=p.get)
    if p[1] > p[3] and p[5] > p[3]:
        return "U-shaped"
    if peak >= 4 and p[1] > p[2]:
        return "J-shaped"
    if peak >= 4:
        return f"left-skewed (negatively skewed), single peak at {peak} stars, no low-end spike"
    return f"single peak at {peak} stars"


def plot_rating_distribution(dist, shape):
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(dist["rating"], dist["percent"], color=BLUE, width=0.6)
    for b, pct, cnt in zip(bars, dist["percent"], dist["count"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                f"{pct:.1f}%\n({cnt:,})", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xlabel("Rating (stars)")
    ax.set_ylabel("Share of all observed ratings (%)")
    ax.set_title(f"ML-1M training ratings - {shape.split(',')[0]}", color=INK)
    ax.set_ylim(0, dist["percent"].max() * 1.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "T3_rating_distribution.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# T4 - popularity concentration
# ---------------------------------------------------------------------------
def top_items_share(items, fraction=0.10):
    """Share of all ratings received by the top `fraction` most-rated items."""
    ranked = items.sort_values("n_ratings", ascending=False).reset_index(drop=True)
    n_top = int(np.ceil(fraction * len(ranked)))
    share = ranked["n_ratings"].iloc[:n_top].sum() / ranked["n_ratings"].sum() * 100
    return ranked, n_top, float(share)


def plot_popularity_curve(ranked, n_top, share):
    cum = ranked["n_ratings"].cumsum() / ranked["n_ratings"].sum() * 100
    x = np.arange(1, len(ranked) + 1) / len(ranked) * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, cum, color=BLUE, linewidth=2)
    ax.axvline(n_top / len(ranked) * 100, color=INK2, linestyle="--", linewidth=1)
    ax.scatter([n_top / len(ranked) * 100], [share], color=BLUE, s=40, zorder=3,
               edgecolor="white", linewidth=2)
    ax.annotate(f"top 10% of items ({n_top}) = {share:.1f}% of ratings",
                (n_top / len(ranked) * 100, share), xytext=(18, share - 12),
                color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2))
    ax.set_xlabel("Items, most-rated first (% of catalogue)")
    ax.set_ylabel("Cumulative share of ratings (%)")
    ax.set_title("Popularity concentration (long tail)", color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "T4_popularity_concentration.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# T5 / T6 - rater classes
# ---------------------------------------------------------------------------
def classify_raters(users):
    """Rule (reproducible, stated in the report):
         mu    = mean of all user averages
         sigma = population std of all user averages
         strict   : r_bar_u <  mu - 0.5*sigma
         generous : r_bar_u >  mu + 0.5*sigma
         moderate : otherwise
    """
    mu = users["mean_rating"].mean()
    sigma = users["mean_rating"].std(ddof=0)
    low, high = mu - CLASS_WIDTH * sigma, mu + CLASS_WIDTH * sigma
    users = users.copy()
    users["rater_class"] = np.where(users["mean_rating"] < low, "strict",
                           np.where(users["mean_rating"] > high, "generous", "moderate"))
    return users, {"mu_user_means": float(mu), "sigma_user_means": float(sigma),
                   "strict_below": float(low), "generous_above": float(high)}


def class_summary(users):
    g = users.groupby("rater_class")
    out = pd.DataFrame({
        "n_users": g.size(),
        "percent_users": g.size() / len(users) * 100,
        "mean_of_user_means": g["mean_rating"].mean(),
        "mean_n_ratings": g["n_ratings"].mean(),
        "median_n_ratings": g["n_ratings"].median(),
        "mean_std_rating": g["std_rating"].mean(),
        "share_of_all_ratings_pct": g["n_ratings"].sum() / users["n_ratings"].sum() * 100,
    }).reindex(["strict", "moderate", "generous"])
    return out.reset_index()


def plot_user_means(users, rule):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(users["mean_rating"], bins=40, color=BLUE, edgecolor="white", linewidth=1)
    top = ax.get_ylim()[1] * 0.97
    lo, hi = rule["strict_below"], rule["generous_above"]
    ax.axvline(lo, color=INK2, linestyle="--", linewidth=1)
    ax.axvline(hi, color=INK2, linestyle="--", linewidth=1)
    ax.text(lo - 0.04, top, f"strict\n< {lo:.2f}", fontsize=8, color=INK, va="top", ha="right")
    ax.text(hi + 0.04, top, f"generous\n> {hi:.2f}", fontsize=8, color=INK, va="top", ha="left")
    ax.text((lo + hi) / 2, -top * 0.0 + top * 1.06, "moderate", fontsize=8, color=INK, ha="center")
    ax.set_ylim(0, top * 1.12)
    ax.set_xlabel("User average rating (stars)")
    ax.set_ylabel("Number of users")
    ax.set_title("Distribution of user average ratings with class cut-offs", color=INK)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "T5_user_mean_distribution.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# T7 - activity vs average rating
# ---------------------------------------------------------------------------
def activity_vs_mean(users):
    log_n = np.log10(users["n_ratings"])
    r_pearson_raw = pearson(users["n_ratings"], users["mean_rating"])
    r_pearson_log = pearson(log_n, users["mean_rating"])
    # Spearman = Pearson on ranks (ties get the average rank)
    rho_spearman = pearson(users["n_ratings"].rank(), users["mean_rating"].rank())

    # Activity quintiles: 5 equal-sized groups by number of ratings
    users = users.copy()
    users["activity_quintile"] = pd.qcut(users["n_ratings"].rank(method="first"), 5,
                                         labels=["Q1 (least)", "Q2", "Q3", "Q4", "Q5 (most)"])
    by_q = users.groupby("activity_quintile", observed=True).agg(
        n_users=("user_id", "count"),
        min_n=("n_ratings", "min"), max_n=("n_ratings", "max"),
        mean_of_user_means=("mean_rating", "mean"),
        mean_std_rating=("std_rating", "mean")).reset_index()
    stats = {"pearson_n_vs_mean": r_pearson_raw,
             "pearson_log10n_vs_mean": r_pearson_log,
             "spearman_n_vs_mean": rho_spearman}
    return stats, by_q


def plot_activity_vs_mean(users, by_q, stats):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter(users["n_ratings"], users["mean_rating"], s=8, color=BLUE, alpha=0.25,
               linewidth=0, label="one user")
    # mean rating per activity quintile, drawn at the quintile's median activity
    mids = [users[(users.n_ratings >= lo) & (users.n_ratings <= hi)]["n_ratings"].median()
            for lo, hi in zip(by_q["min_n"], by_q["max_n"])]
    ax.plot(mids, by_q["mean_of_user_means"], color=ORANGE, linewidth=2, marker="o",
            markersize=8, markeredgecolor="white", markeredgewidth=2,
            label="mean per activity quintile")
    ax.set_xscale("log")
    ax.set_xlabel("Number of ratings per user (log scale)")
    ax.set_ylabel("User average rating (stars)")
    ax.set_title(f"Activity vs average rating  (Spearman rho = {stats['spearman_n_vs_mean']:.3f})",
                 color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "T7_activity_vs_mean.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# T8 and Q1.2 - same average, different histories
# ---------------------------------------------------------------------------
def pair_comparison(df_by_user, u, v):
    """Overlap and similarity of two users on their co-rated items."""
    ru, rv = df_by_user[u], df_by_user[v]            # Series indexed by item_id
    common = ru.index.intersection(rv.index)
    union = ru.index.union(rv.index)
    x, y = ru.loc[common].to_numpy(), rv.loc[common].to_numpy()
    return {"user_a": u, "user_b": v, "n_corated": len(common),
            "jaccard": len(common) / len(union) if len(union) else np.nan,
            "raw_cosine_corated": raw_cosine(x, y) if len(common) else np.nan,
            "pearson_corated": pearson(x, y) if len(common) >= 2 else np.nan}


def same_mean_trio(df, users, df_by_user):
    """Pick 3 users whose averages are within +/- SAME_MEAN_TOL of the median
    user average: the most consistent rater (lowest std), the most polarised
    rater (highest std), and the most active remaining user."""
    ref = users["mean_rating"].median()
    pool = users[(users["mean_rating"] - ref).abs() <= SAME_MEAN_TOL]
    a = pool.loc[pool["std_rating"].idxmin()]
    b = pool.loc[pool["std_rating"].idxmax()]
    rest = pool[~pool["user_id"].isin([a.user_id, b.user_id])]
    c = rest.loc[rest["n_ratings"].idxmax()]
    trio = [int(a.user_id), int(b.user_id), int(c.user_id)]

    profile = users[users["user_id"].isin(trio)].set_index("user_id").loc[trio].reset_index()
    hist = (df[df["user_id"].isin(trio)].groupby(["user_id", "rating"]).size()
            .unstack(fill_value=0).reindex(columns=[1, 2, 3, 4, 5], fill_value=0))
    hist.columns = [f"count_{s}_star" for s in hist.columns]
    profile = profile.merge(hist.reset_index(), on="user_id")
    profile["role"] = ["lowest std (consistent)", "highest std (polarised)", "most active"]
    pairs = pd.DataFrame([pair_comparison(df_by_user, u, v) for u, v in combinations(trio, 2)])
    return ref, len(pool), profile, pairs, pool


def opposite_taste_pairs(pool, df_by_user, top=5):
    """Q1.2 evidence: among users with (nearly) the same average, find pairs with
    enough co-rated items and the MOST NEGATIVE Pearson correlation."""
    ids = pool["user_id"].tolist()
    rows = []
    for u, v in combinations(ids, 2):
        res = pair_comparison(df_by_user, u, v)
        if res["n_corated"] >= MIN_CORATED and not np.isnan(res["pearson_corated"]):
            rows.append(res)
    found = pd.DataFrame(rows).sort_values("pearson_corated").head(top)
    means = pool.set_index("user_id")["mean_rating"]
    found["mean_a"] = found["user_a"].map(means)
    found["mean_b"] = found["user_b"].map(means)
    return found, len(rows)


# ---------------------------------------------------------------------------
# Q1.3 evidence - reliability of an average
# ---------------------------------------------------------------------------
def item_mean_reliability(items):
    """Standard error of an item mean: SE = s / sqrt(n), sample std (ddof=1).
    Undefined for n = 1. Small n -> large or undefined uncertainty."""
    items = items.copy()
    sample_std = items["std_rating"] * np.sqrt(items["n_ratings"] / (items["n_ratings"] - 1))
    items["std_error"] = np.where(items["n_ratings"] > 1,
                                  sample_std / np.sqrt(items["n_ratings"]), np.nan)
    perfect_few = items[(items["mean_rating"] == 5.0) & (items["n_ratings"] <= 2)]
    popular_43 = items[(items["n_ratings"] >= 500) & (items["mean_rating"].between(4.25, 4.35))]
    return items, perfect_few, popular_43


# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_training_data()
    summary = {}

    # T1
    users, items, dist = user_statistics(df), item_statistics(df), global_distribution(df)
    dist.to_csv(OUT_DIR / "T1_global_rating_distribution.csv", index=False)

    # T2
    summary["T2_density_sparsity"] = density_sparsity(df)

    # T3
    shape = classify_shape(dist)
    plot_rating_distribution(dist, shape)
    summary["T3_shape"] = shape

    # T4
    ranked, n_top, share = top_items_share(items)
    plot_popularity_curve(ranked, n_top, share)
    summary["T4_top10pct_items"] = {"n_items_in_top10pct": n_top, "share_of_ratings_pct": share,
                                    "min_ratings_to_be_in_top10pct": int(ranked["n_ratings"].iloc[n_top - 1])}

    # T5 / T6
    users, rule = classify_raters(users)
    classes = class_summary(users)
    classes.to_csv(OUT_DIR / "T6_rater_class_summary.csv", index=False)
    plot_user_means(users, rule)
    summary["T5_rule"] = rule

    # T1 tables are saved after T5 so user_stats also carries the rater class
    users.to_csv(OUT_DIR / "T1_user_stats.csv", index=False)
    items.to_csv(OUT_DIR / "T1_item_stats.csv", index=False)
    summary["T1_users_n_ratings"] = users["n_ratings"].describe().to_dict()
    summary["T1_items_n_ratings"] = items["n_ratings"].describe().to_dict()
    summary["Q1_1_user_mean_spread"] = {
        "min": float(users["mean_rating"].min()), "max": float(users["mean_rating"].max()),
        "std": float(users["mean_rating"].std(ddof=0)),
        "pct_users_mean_below_3": float((users["mean_rating"] < 3).mean() * 100),
        "pct_users_mean_above_4": float((users["mean_rating"] > 4).mean() * 100),
        "pct_ratings_4_or_5": float(dist.loc[dist.rating >= 4, "percent"].sum())}

    # T7
    corr, by_q = activity_vs_mean(users)
    by_q.to_csv(OUT_DIR / "T7_activity_quintiles.csv", index=False)
    plot_activity_vs_mean(users, by_q, corr)
    summary["T7_correlations"] = corr

    # T8 + Q1.2
    df_by_user = {u: g.set_index("item_id")["rating"] for u, g in df.groupby("user_id")}
    ref, pool_size, trio, trio_pairs, pool = same_mean_trio(df, users, df_by_user)
    trio.to_csv(OUT_DIR / "T8_same_mean_users_profile.csv", index=False)
    trio_pairs.to_csv(OUT_DIR / "T8_same_mean_users_pairs.csv", index=False)
    opposite, n_pairs_checked = opposite_taste_pairs(pool, df_by_user)
    opposite.to_csv(OUT_DIR / "Q1_2_same_mean_opposite_taste_pairs.csv", index=False)
    summary["T8"] = {"reference_mean_median": float(ref), "tolerance": SAME_MEAN_TOL,
                     "users_in_pool": pool_size, "pairs_checked_for_Q1_2": n_pairs_checked}

    # Q1.3
    items_se, perfect_few, popular_43 = item_mean_reliability(items)
    perfect_few.to_csv(OUT_DIR / "Q1_3_items_mean5_few_ratings.csv", index=False)
    popular_43.to_csv(OUT_DIR / "Q1_3_items_mean4.3_500plus.csv", index=False)
    summary["Q1_3"] = {"items_mean_5_with_<=2_ratings": len(perfect_few),
                       "items_mean_~4.3_with_>=500_ratings": len(popular_43),
                       "median_SE_of_those_popular_items": float(items_se.loc[popular_43.index, "std_error"].median())
                       if len(popular_43) else None}

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    # ---- console report (rounded for display only) ----
    pd.set_option("display.width", 140)
    print("T1 global distribution:\n", dist.round(2).to_string(index=False))
    print("\nT2:", {k: round(v, 4) if isinstance(v, float) else v
                    for k, v in summary["T2_density_sparsity"].items()})
    print("\nT3 shape:", shape)
    print("\nT4:", {k: round(v, 2) for k, v in summary["T4_top10pct_items"].items()})
    print("\nT5 rule:", {k: round(v, 3) for k, v in rule.items()})
    print("\nT6 classes:\n", classes.round(2).to_string(index=False))
    print("\nT7 correlations:", {k: round(v, 3) for k, v in corr.items()})
    print(by_q.round(3).to_string(index=False))
    print(f"\nT8 users with mean within {ref:.3f} +/- {SAME_MEAN_TOL} ({pool_size} users):")
    print(trio.round(3).to_string(index=False))
    print(trio_pairs.round(3).to_string(index=False))
    print("\nQ1.2 same-mean pairs with most negative Pearson (>= "
          f"{MIN_CORATED} co-rated):\n", opposite.round(3).to_string(index=False))
    print("\nQ1.3:", summary["Q1_3"])
    print(f"\nAll outputs saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
