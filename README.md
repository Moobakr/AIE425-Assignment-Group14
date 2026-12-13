# AIE425 Intelligent Recommender Systems – Assignment 1 (Group 14)
Neighborhood CF & Clustering in CF – Fall 2026/27

| Track | Owner | Parts |
|---|---|---|
| A | Mohamed Waleed (222101448) | Section 1 Part 1; Section 3 Part 3 |
| B | Mohamed AbuBakr Ali (222101295) | Section 1 Part 2; Section 3 Part 2 |
| C | Kareem Osama (222101196) | Section 2 Part 1; Section 3 Part 1 |
| D | Whole group | Section 2 Part 2; Section 3 Part 4; integration |

## Dataset
MovieLens 1M (ML-1M) – https://grouplens.org/datasets/movielens/1m/
(download: https://files.grouplens.org/datasets/movielens/ml-1m.zip).
Citation: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
ACM TiiS 5, 4, Article 19. https://doi.org/10.1145/2827872

Statistics: 6,040 users · 3,706 rated items · 1,000,209 ratings · scale 1–5 (integers).

The raw files are in `dataset/ml-1m/`. If missing, download the zip above and extract it there.

## Shared experimental setup (all tracks use these files – do not regenerate)
Created by `python utils/data_prep.py` (seed **425**), saved in `dataset/processed/`:

| File | Rows | Use |
|---|---|---|
| `train_full.csv` | 800,194 (80%) | Section 1 statistics, final model fitting, clustering features |
| `train_fit.csv` | 640,199 | Fitting while tuning β and k |
| `val.csv` | 159,995 (20% of training) | Parameter selection |
| `test.csv` | 200,015 (20%) | Final MAE / RMSE / coverage only |
| `target_users.csv` | 30 | Target users: 10 low / 10 medium / 10 high activity |

Splitting procedure: random 20% hold-out with a seeded generator; any held-out rating whose user or
item would be missing from training is moved back to training (27 rows for test, 44 for validation).
Target users: ≥ 20 training and ≥ 10 test ratings; activity groups are terciles of training-rating
count (cut-offs 79 and 171); 10 users drawn per group with the same seed. See `split_report.json`.

## Setup and running (Visual Studio Code, Python 3)
```
pip install -r requirements.txt
python utils/data_prep.py                                       # shared split (already generated)
python section1_statistical_analysis/part2_corating_similarity.py   # Track B, Section 1 Part 2
```
All paths are relative to each script's location. Outputs are written to `results/`.

## Repository structure
```
dataset/            raw ML-1M + processed shared split
section1_statistical_analysis/
section2_neighborhood_cf/{user_based,item_based,significance_weighting}/
section3_clustering_cf/{kmeans,neighbor_preservation,complexity}/
utils/              shared code (data_prep.py)
results/            generated tables and figures, one folder per part
report/             final report (PDF + Word)
```
