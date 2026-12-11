"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - SHARED UTILITY (used by all tracks)
Author: Mohamed AbuBakr Ali (222101295), Track B

Purpose
-------
Builds the ONE shared experimental setup that every track must use:
    1. Load MovieLens 1M ratings.
    2. Clean: remove invalid ratings and duplicate (user, item) records.
    3. Test split: 20% of observed ratings, seed 425, with every test user and
       test item still present in training.
    4. Validation split: 20% of the remaining training ratings, same rule.
    5. Select 30 target users (>= 20 training ratings, >= 10 eligible test
       ratings), 10 each from low / medium / high activity.

Run once from VS Code:   python utils/data_prep.py
Outputs go to dataset/processed/. Do NOT re-run with different settings
without telling the group - every result depends on these files.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425
TEST_FRACTION = 0.20
VAL_FRACTION = 0.20
N_TARGETS_PER_GROUP = 10          # 3 activity groups x 10 = 30 target users
MIN_TRAIN_RATINGS = 20
MIN_TEST_RATINGS = 10

# All paths are relative to THIS file, so the code runs on any machine.
ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "dataset" / "ml-1m" / "ratings.dat"
OUT_DIR = ROOT / "dataset" / "processed"


def load_ratings(path):
    """Read ratings.dat (format: UserID::MovieID::Rating::Timestamp)."""
    df = pd.read_csv(path, sep="::", engine="python",
                     names=["user_id", "item_id", "rating", "timestamp"])
    return df


def clean_ratings(df):
    """Remove invalid rows and duplicate (user, item) pairs.

    Conflict rule: if a user rated the same item more than once, keep the
    LATEST rating (largest timestamp), because it is the user's most recent
    opinion. Returns the cleaned frame and a small report dictionary.
    """
    report = {"raw_rows": len(df)}

    df = df.dropna(subset=["user_id", "item_id", "rating"])
    valid = df["rating"].between(1, 5) & (df["rating"] == df["rating"].round())
    report["invalid_rows_removed"] = int((~valid).sum())
    df = df[valid]

    before = len(df)
    df = df.sort_values("timestamp").drop_duplicates(["user_id", "item_id"], keep="last")
    report["duplicate_rows_removed"] = before - len(df)

    df = df.sort_values(["user_id", "item_id"]).reset_index(drop=True)
    report["clean_rows"] = len(df)
    return df, report


def split_keep_represented(df, fraction, rng):
    """Randomly hold out `fraction` of rows, keeping every held-out user and
    item represented in the remaining (training) rows.

    Step 1: shuffle row positions with the seeded generator, take the first
            fraction as the hold-out set.
    Step 2: repair - if a user or item appears in the hold-out set but has NO
            row left in training, move one of its hold-out rows back to
            training. Repeat until nothing is missing.
    Returns (train_df, holdout_df, number_of_rows_moved_back).
    """
    df = df.reset_index(drop=True)          # row labels = positions 0..N-1
    n_hold = int(round(fraction * len(df)))
    order = rng.permutation(len(df))
    is_hold = np.zeros(len(df), dtype=bool)
    is_hold[order[:n_hold]] = True

    moved = 0
    while True:
        train_part = df[~is_hold]
        missing_rows = []
        for col in ["user_id", "item_id"]:
            in_train = set(train_part[col])
            hold_part = df[is_hold]
            lost = hold_part[~hold_part[col].isin(in_train)]
            # one row per lost user/item is enough to make it represented
            missing_rows.extend(lost.drop_duplicates(col).index.tolist())
        if not missing_rows:
            break
        is_hold[np.unique(missing_rows)] = False
        moved += len(np.unique(missing_rows))

    return df[~is_hold].copy(), df[is_hold].copy(), moved


def select_target_users(train_df, test_df, rng):
    """Pick 30 target users covering low / medium / high activity.

    Eligible: >= 20 training ratings and >= 10 test ratings (every test item
    is in training, so every test rating is predictable in principle).
    Activity = number of training ratings. Groups are the terciles (33rd and
    67th percentiles) of activity among eligible users; 10 users are drawn at
    random from each group with the fixed seed.
    """
    n_train = train_df.groupby("user_id").size()
    n_test = test_df.groupby("user_id").size()
    stats = pd.DataFrame({"n_train": n_train, "n_test": n_test}).fillna(0).astype(int)
    eligible = stats[(stats.n_train >= MIN_TRAIN_RATINGS) & (stats.n_test >= MIN_TEST_RATINGS)].copy()

    q1, q2 = eligible["n_train"].quantile([1 / 3, 2 / 3])
    eligible["activity"] = np.where(eligible.n_train <= q1, "low",
                                    np.where(eligible.n_train <= q2, "medium", "high"))

    picks = []
    for group in ["low", "medium", "high"]:
        pool = eligible[eligible.activity == group].index.to_numpy()
        chosen = rng.choice(pool, size=N_TARGETS_PER_GROUP, replace=False)
        picks.append(eligible.loc[sorted(chosen)])
    targets = pd.concat(picks).reset_index().rename(columns={"index": "user_id"})
    info = {"eligible_users": len(eligible), "tercile_cutoffs": [float(q1), float(q2)]}
    return targets, info


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)   # ONE generator, used in a fixed order

    ratings, report = clean_ratings(load_ratings(RAW_FILE))

    train_full, test, moved_test = split_keep_represented(ratings, TEST_FRACTION, rng)
    train_fit, val, moved_val = split_keep_represented(train_full, VAL_FRACTION, rng)
    targets, target_info = select_target_users(train_full, test, rng)

    cols = ["user_id", "item_id", "rating", "timestamp"]
    train_full[cols].to_csv(OUT_DIR / "train_full.csv", index=False)  # 80%: final fitting
    train_fit[cols].to_csv(OUT_DIR / "train_fit.csv", index=False)    # 64%: fit during tuning
    val[cols].to_csv(OUT_DIR / "val.csv", index=False)                # 16%: parameter selection
    test[cols].to_csv(OUT_DIR / "test.csv", index=False)              # 20%: final evaluation
    targets.to_csv(OUT_DIR / "target_users.csv", index=False)

    report.update({
        "seed": SEED,
        "n_users": int(ratings.user_id.nunique()),
        "n_items": int(ratings.item_id.nunique()),
        "train_full_rows": len(train_full), "test_rows": len(test),
        "test_rows_moved_back_to_train": moved_test,
        "train_fit_rows": len(train_fit), "val_rows": len(val),
        "val_rows_moved_back_to_train": moved_val,
        "test_fraction_actual": len(test) / len(ratings),
        "val_fraction_of_train_actual": len(val) / len(train_full),
        **target_info,
        "targets_per_group": targets.activity.value_counts().to_dict(),
    })
    with open(OUT_DIR / "split_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
