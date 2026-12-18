# Section 3 Part 1 - clustering quality vs recommendation quality (Track C, kareem osama 222101196)

Run from the repo root (needs `dataset/processed/*.csv`, numpy, pandas, scipy, matplotlib):

    python section3_clustering_cf/kmeans/run_section3_part1.py

| file | purpose |
|---|---|
| kmeans_core.py | features, Z-score, K-means (hand-written), WCSS, exact silhouette, elbow rule |
| test_kmeans.py | Lecture 10 examples, silhouette brute-force check, feature/Z-score checks |
| cs31_run_kmeans.py | K in {5,10,15,20,30,50}, selection, profiles, figures, cluster hand-off files |
| cs31_clustered_cf.py | clustered vs global MCS user-based CF (beta=20, k=40), cost, Q3.1-Q3.4 evidence |

Uses `section2_neighborhood_cf/user_based/{similarity,ubcf}.py` (CandidateBlock restricts neighbours to a cluster).
Seed 425. Outputs in `results/section3_part1/`.

Hand-off: `handoff_cluster_assignments_all_K.csv` (user_id, cluster_K5..K50) and `cs31_selected_k.json`,
`cs31_cluster_sizes.csv`, `cs31_clustered_vs_global.csv` (cost numbers), `handoff_predictions_clustered_vs_global_test.csv`.
Timings are wall-clock on one machine and vary between runs; computation counts are exact.
