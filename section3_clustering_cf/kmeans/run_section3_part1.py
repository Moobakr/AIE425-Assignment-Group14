"""
AIE425 Intelligent Recommender Systems - Fall 2026/27 - Assignment 1
Group 14 - Track C - Section 3 Part 1: runs everything in order.
Author: kareem osama (222101196)
Prerequisite: dataset/processed/*.csv from the group (utils/data_prep.py). Run from the repo root:
    python section3_clustering_cf/kmeans/run_section3_part1.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ["test_kmeans.py", "cs31_run_kmeans.py", "cs31_clustered_cf.py"]:
    print(f"\n===== {script} =====", flush=True)
    r = subprocess.run([sys.executable, str(HERE / script)])
    if r.returncode != 0:
        sys.exit(f"{script} failed")
print("\nSection 3 Part 1 finished. Results are in results/section3_part1/")
