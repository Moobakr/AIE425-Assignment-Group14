# Section 3 Part 3 - Computational complexity challenge (Track A, Mohamed Waleed 222101448)

Run from the repo root after Section 2 Part 1, Section 3 Part 1 and Section 3 Part 2
(needs their result files; numpy, pandas, scipy, matplotlib). Takes about 2 minutes:

    python section3_clustering_cf/complexity/part3_complexity.py

Compares global, strict-cluster and boundary-relaxed user-based CF (mcs, beta = 20, k = 40) using the
shared `similarity.py` / `ubcf.py`, Track C's K-means labels and Track B's relaxation rule.
Outputs in `results/section3_part3/`:

| file | task |
|---|---|
| T1_4_7_8_comparisons_memory_imbalance.csv | C_global, C_cluster, reduction %, factor, memory (8-byte floats), balanced vs actual per K |
| Q3_11_same_K_different_partitions.csv | same K, different size patterns |
| T5_6_10_offline_measured.csv | measured offline cost: K-means fit, cluster blocks, all-pairs similarity tables |
| T5_6_9_online_measured.csv | measured online cost (similarity + prediction stages) and MAE / RMSE / coverage per K and R |
| R8_final_complexity_comparison.csv | final table for Part 4 |
| F1_theory_vs_measured_reduction.png, F2_effect_of_K_online.png, F3_cluster_imbalance.png | figures |
| summary.json | configuration, consistency checks with Tracks B and C, Q3.12 break-even |
| REPORT_MATERIAL_section3_part3.md | numbers, interpretation, answers to Q3.9-Q3.12 |

Comparison counts and memory are exact; timings are medians of 3 runs and vary between machines and runs.

## Section 3 Part 4 — Final engineering decision (Track D)

After completing Sections 1 and 2 and Section 3 Parts 1–3, run these commands from the project root.

    python section3_clustering_cf/complexity/run_section3_part4.py
    python section3_clustering_cf/complexity/test_final_decision.py

The first command compares the six configurations and writes R9, R10 and the confidence
record to `results/section3_part4/`. The second checks the comparison and recommendation.
