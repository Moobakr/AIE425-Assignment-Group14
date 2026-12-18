"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 2 Part 1: run everything in the required order
Author: kareem osama (222101196)

"""
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STEPS = [
    ("similarity tests", HERE / "test_similarity.py"),
    ("CS1 similarity ranking", HERE / "cs1_similarity_ranking.py"),
    ("CS2 discount factor", HERE.parent / "significance_weighting" / "user_based_discount.py"),
    ("CS3 neighbourhood size", HERE / "cs3_neighborhood_size.py"),
    ("Q2.1-Q2.8 evidence", HERE / "question_evidence.py"),
]

if __name__ == "__main__":
    for name, path in STEPS:
        print(f"\n===== {name} =====", flush=True)
        t0 = time.perf_counter()
        runpy.run_path(str(path), run_name="__main__")
        print(f"[{name}: {time.perf_counter() - t0:.1f}s]", flush=True)
    print("\nAll Section 2 Part 1 steps finished. See results/section2_part1/")
