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
python utils/data_prep.py                                            # shared split (already generated)
python section1_statistical_analysis/rating_stats.py                 # Track A, Section 1 Part 1
python section1_statistical_analysis/part2_corating_similarity.py    # Track B, Section 1 Part 2
python section2_neighborhood_cf/user_based/run_section2_part1.py     # Track C, Section 2 Part 1
python section3_clustering_cf/kmeans/run_section3_part1.py           # Track C, Section 3 Part 1 (after Section 2 Part 1)
python section3_clustering_cf/neighbor_preservation/part2_missing_neighbor.py  # Track B, Section 3 Part 2
python section3_clustering_cf/complexity/part3_complexity.py         # Track A, Section 3 Part 3 (after all of the above)
```
Run order matters for Section 3: Section 3 Part 1 reads `results/section2_part1/best_config.json`, and
Sections 3 Part 2 / Part 3 read the cluster hand-off files in `results/section3_part1/`.
All paths are relative to each script's location. Outputs are written to `results/`.

## Repository structure
```
dataset/
  ml-1m/                         raw ML-1M files
  processed/                     shared split (seed 425) - do not regenerate
section1_statistical_analysis/
  rating_stats.py                Track A - S1 Part 1 (README_section1_part1.md)
  part2_corating_similarity.py   Track B - S1 Part 2
section2_neighborhood_cf/
  user_based/                    Track C - S2 Part 1: similarity.py, ubcf.py (shared CF core), case studies
  significance_weighting/        Track C - S2 Part 1 discount factor (user-based)
  item_based/                    Track D - S2 Part 2
section3_clustering_cf/
  kmeans/                        Track C - S3 Part 1
  neighbor_preservation/         Track B - S3 Part 2
  complexity/                    Track A - S3 Part 3 (part3_complexity.py)
utils/
  data_prep.py                   shared split (Track B)
  metrics.py                     MAE / RMSE / coverage (Track C)
results/                         one folder per part: section1_part1, section1_part2, section2_part1, section3_part1, ...
report/                          final report (PDF + Word)
```

Shared code used across tracks: `section2_neighborhood_cf/user_based/similarity.py` and `ubcf.py`
(raw cosine, mean-centred cosine, Pearson, discounting, prediction; `CandidateBlock` restricts the
neighbour search to one cluster) and `utils/metrics.py`. Change them only after telling the group.
