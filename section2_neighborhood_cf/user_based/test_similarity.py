"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 2 Part 1
Author: kareem osama (222101196)

Verification of similarity.py:
  Test A: the Lecture 6 news-app example (5 users, 6 items, target = user 3).
  Test B: brute-force pure-Python formulas vs the fast matrix version,
          on random (target, candidate) pairs from the real training data.
Run:  python section2_neighborhood_cf/user_based/test_similarity.py
"""
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from similarity import RatingMatrix, similarity_to_all, discount

ROOT = Path(__file__).resolve().parents[2]


# ---------- slow, obviously-correct reference implementation ----------
def brute(ru, rv, own_mean_u, own_mean_v, method):
    """ru, rv: dict item -> rating."""
    P = sorted(set(ru) & set(rv))
    if len(P) < 2:
        return float("nan")
    if method == "cosine":
        a = [ru[i] for i in P]; b = [rv[i] for i in P]
    elif method == "mcs":
        a = [ru[i] - own_mean_u for i in P]; b = [rv[i] - own_mean_v for i in P]
    else:  # pcc: means over co-rated items only
        mu = sum(ru[i] for i in P) / len(P); mv = sum(rv[i] for i in P) / len(P)
        a = [ru[i] - mu for i in P]; b = [rv[i] - mv for i in P]
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return float("nan") if den < 1e-12 else sum(x * y for x, y in zip(a, b)) / den


def test_lecture_example():
    # items 1..6 = Nabd, BBC, Zagel, Extra News, Sky News, Qahera News
    data = {1: [7, 6, 7, 4, 5, 4], 2: [6, 7, None, 4, 3, 4], 3: [None, 3, 3, 1, 1, None],
            4: [1, 2, 2, 3, 3, 4], 5: [1, None, 1, 2, 3, 3]}
    rows = [(u, i + 1, r) for u, v in data.items() for i, r in enumerate(v) if r is not None]
    rm = RatingMatrix(pd.DataFrame(rows, columns=["user_id", "item_id", "rating"]))
    t = rm.u_index[3]
    # Lecture 6 slides: MCS = .894 .938 -1 -.817 ; PCC = .894 .916 -1 -.817 (users 1,2,4,5)
    # Cosine (0.956 .981 .789 .645) and MCS match the slides.
    # PCC for users 2 and 5: the slides (0.916, -0.817) centre the TARGET by its full
    # mean (2), which contradicts the slides' own definition (mean of co-rated items
    # only: target's mean over the 3 items shared with user 2 is 1.67, not 2).
    # Strict definition by hand: user 2 -> 4.667/(2.944*1.633)=0.971 ; user 5 -> -2/(1.414*1.633)=-0.866.
    expected = {"cosine": {1: .956, 2: .981, 4: .789, 5: .645},
                "mcs": {1: .894, 2: .938, 4: -1.0, 5: -.817},
                "pcc": {1: .894, 2: .971, 4: -1.0, 5: -.866}}
    ok = True
    for m in ["cosine", "mcs", "pcc"]:
        sim, n = similarity_to_all(rm, t, m)
        line = {u: round(float(sim[rm.u_index[u]]), 3) for u in [1, 2, 4, 5]}
        print(f"  {m:6s} {line}")
        for u, e in expected.get(m, {}).items():
            if not np.isfinite(line[u]) or abs(line[u] - e) > 0.0015:
                ok = False; print(f"    MISMATCH user {u}: got {line[u]}, lecture {e}")
    # Lecture 8: DF with beta=3 and n=4 common -> 1 ; n=2 -> 0.667
    print("  discount(0.965, n=2, beta=3) =", round(float(discount(np.array([.965]), np.array([2]), 3)[0]), 3), "(lecture 0.643)")
    ok = ok and np.isclose(discount(np.array([.965]), np.array([2]), 3)[0], .965*2/3)
    print("  Test A:", "PASS" if ok else "FAIL")
    return ok


def test_against_bruteforce(n_targets=6, n_cands=300, seed=425):
    train = pd.read_csv(ROOT / "dataset" / "processed" / "train_full.csv")
    rm = RatingMatrix(train)
    by_user = {u: dict(zip(g.item_id, g.rating)) for u, g in train.groupby("user_id")}
    means = train.groupby("user_id").rating.mean().to_dict()
    tg = pd.read_csv(ROOT / "dataset" / "processed" / "target_users.csv").user_id.tolist()
    rnd = random.Random(seed)
    worst, checked, nan_match = 0.0, 0, True
    for u in rnd.sample(tg, n_targets):
        cands = rnd.sample([x for x in by_user if x != u], n_cands)
        for m in ["cosine", "mcs", "pcc"]:
            sim, n = similarity_to_all(rm, rm.u_index[u], m)
            for v in cands:
                ref = brute(by_user[u], by_user[v], means[u], means[v], m)
                got = sim[rm.u_index[v]]
                if math.isnan(ref) != math.isnan(got):
                    nan_match = False
                elif not math.isnan(ref):
                    worst = max(worst, abs(ref - got)); checked += 1
    print(f"  compared {checked} defined pairs; largest |difference| = {worst:.2e}; "
          f"undefined(NaN) pattern identical = {nan_match}")
    ok = worst < 1e-9 and nan_match
    print("  Test B:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    print("Test A - Lecture 6/8 worked example")
    a = test_lecture_example()
    print("Test B - fast version vs brute force on real data")
    b = test_against_bruteforce()
    if not (a and b):
        raise SystemExit("SOMETHING FAILED")
    print("ALL PASSED")
