Group 14 | Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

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

Download the official archive and extract its ml-1m folder into dataset/ so that
`dataset/ml-1m/ratings.dat` exists. Run the preparation command once before the analysis.
The [GroupLens usage terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)
require separate permission for redistribution. The current checkout uses the official download link. Earlier Git commits contain the original dataset and splits. The four rating splits are regenerated locally.
The public result tables retain model outputs. The 20 tables containing observed ratings or
timestamps have public copies under each part's `public/` directory with those fields omitted.
Worked examples in the report and supporting analysis illustrate the calculations. The original run used Python 3.15.2 and the versions recorded in requirements.txt.

## Report and evidence index

Open the [PDF](report/AIE425_Assignment%201_Group14_Report.pdf) or [Word report](report/AIE425_Assignment%201_Group14_Report.docx).
The executive summary is on page 2. Pages 3–4 explain the protocol. The comparison, conclusions and references
are on pages 30–31, followed by supporting calculations and tables on pages 32–36.

| Evidence | Report pages | Saved results |
|---|---|---|
| R1 · Dataset profile | 3–7 | [Distributions and user behavior](results/section1_part1/) |
| R2 · Similarity counterexamples | 8–10 | [Co-ratings and overlap](results/section1_part2/) |
| R3 · User-based CF | 11–13, 16 | [Rankings, predictions and k sweep](results/section2_part1/) |
| R4 · Significance weighting | 14–15 | [Threshold sweep](results/section2_part1/cs2_beta_sweep.csv) |
| R5 · Item-based CF | 17–19 | [Adjusted cosine and model comparison](results/section2_part2/) |
| R6 · Clustering evaluation | 20–22 | [Scores, sizes and assignments](results/section3_part1/) |
| R7 · Neighbor preservation | 23–26 | [Strict and relaxed search](results/section3_part2/) |
| R8 · Efficiency | 26–28 | [Comparison counts, timing and storage](results/section3_part3/) |
| R9 · Final comparison | 29–30 | [Six models](results/section3_part4/R9_final_comparison.csv) and [confidence record](results/section3_part4/public/confidence_record.csv) |
| R10 · Recommendation | 29–31 | [Decision and limitations](results/section3_part4/REPORT_MATERIAL_section3_part4.md) |

To check the saved run, install the dependencies, follow the [dataset instructions](dataset/README.md),
then run the following from the repository root.

```
python utils/restore_results.py
python utils/verify_pipeline.py
```

The restoration script joins the original observations locally and checks all 20 tables against the saved SHA-256 digests. Full local tables are ignored by Git. To repeat the experiments, use a working copy.
The commands below replace generated files and measured times will vary.

## Shared experimental setup (reuse the same split for every track)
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
python -m pip install -r requirements.txt
python utils/data_prep.py                                            # create the fixed split
python section1_statistical_analysis/rating_stats.py                 # Track A, Section 1 Part 1
python section1_statistical_analysis/part2_corating_similarity.py    # Track B, Section 1 Part 2
python section2_neighborhood_cf/user_based/run_section2_part1.py     # Track C, Section 2 Part 1
python section2_neighborhood_cf/item_based/run_section2_part2.py     # Track D, after Section 2 Part 1
python section2_neighborhood_cf/item_based/test_item_cf.py           # verify formulas and saved predictions
python section3_clustering_cf/kmeans/run_section3_part1.py           # Track C, Section 3 Part 1 (after Section 2 Part 1)
python section3_clustering_cf/neighbor_preservation/part2_missing_neighbor.py  # Track B, Section 3 Part 2
python section3_clustering_cf/complexity/part3_complexity.py         # Track A, Section 3 Part 3 (after all of the above)
python section3_clustering_cf/complexity/complexity_notes.py         # update timings and Q3.9–3.12
python section3_clustering_cf/complexity/run_section3_part4.py       # Track D, after all previous stages
python section3_clustering_cf/complexity/test_final_decision.py      # verify R9 and R10
python section2_neighborhood_cf/user_based/test_similarity.py
python section3_clustering_cf/kmeans/test_kmeans.py
python utils/verify_pipeline.py
```
Run order matters for Section 3: Section 3 Part 1 uses the Section 2 Part 1 configuration (MCS, β = 20,
k = 40, recorded in `results/section2_part1/best_config.json`), and Sections 3 Part 2 / Part 3 read the
cluster hand-off files in `results/section3_part1/`.
All paths are relative to each script's location. Outputs are written to `results/`.

## Evidence and checks

The user-based sweeps save individual predictions in cs2_predictions.csv and cs3_predictions.csv
alongside cs2_discounted_top10.csv. M3_M4 and M5 retain each model’s own MAE and separate
matched columns. M7 and the scatter plot use the intersection of all five user-based variants.
Q37_user_changes.csv reports both comparisons. The number of common observations depends on
the models included. Use the denominator in the corresponding table.

The project defines the public confidence record in results/section3_part4/public/confidence_record.csv as
one row for every request and variant. It records availability, contributing neighbor count,
count divided by k, predicted rating and retrospective absolute error. An empty neighborhood
has fill zero and blank prediction and error. Fill measures support only. It does not estimate a
probability of correctness. Actual ratings and errors are used for evaluation only.

R8 and R9 use MiB for estimated persistent storage. Relaxed offline time adds global and
clustered stage medians and excludes extracting the outside lists. The item offline timing
is unavailable. R9 measures online cost of the same batch on one machine.

## Repository structure
```
dataset/
  ml-1m/                         raw ML-1M files after download
  processed/                     shared split (seed 425)
section1_statistical_analysis/
  rating_stats.py                Track A - S1 Part 1 (README_section1_part1.md)
  part2_corating_similarity.py   Track B - S1 Part 2
section2_neighborhood_cf/
  user_based/                    Track C - S2 Part 1: similarity.py, ubcf.py (shared CF core), case studies
  significance_weighting/        Track C - S2 Part 1 discount factor (user-based)
  item_based/                    Track D - S2 Part 2 (adjusted cosine and comparison)
section3_clustering_cf/
  kmeans/                        Track C - S3 Part 1
  neighbor_preservation/         Track B - S3 Part 2
  complexity/
    part3_complexity.py          Track A - S3 Part 3 benchmarks
    complexity_notes.py          Track A - S3 Part 3 analysis
    run_section3_part4.py        Track D - S3 Part 4 comparison and recommendation
    test_final_decision.py       Track D - R9 and R10 checks
utils/
  data_prep.py                   shared split (Track B)
  metrics.py                     MAE / RMSE / coverage (Track C)
  restore_results.py             restores the full local result tables (whole group)
  verify_pipeline.py             integrated checks of the saved results (whole group)
results/                         one folder per part: section1_part1, section1_part2, section2_part1, section3_part1, ...
report/                          final report (PDF + Word)
```

Section 2 Part 2 reads the saved Part 1 user predictions, configuration and neighbor replacement
summary. See [the item-based analysis](results/section2_part2/REPORT_MATERIAL_section2_part2.md)
for the ranking convention and results. The final comparison can use
`results/section2_part2/best_comparison.csv` and `best_config.json`. `section2_comparison.csv` and
`handoff_best_item_based_predictions_test.csv` have public copies in `results/section2_part2/public/`.
`utils/restore_results.py` reconstructs the full tables in `results/section2_part2/`.

Section 3 Part 4 checks the Section 2 handoffs, selected cluster labels, Part 2 predictions and
Part 3 cost table. It benchmarks all six configurations on the same machine, with three runs per
stage. [R9](results/section3_part4/R9_final_comparison.csv) reports both full and common-pair errors.
[R10](results/section3_part4/REPORT_MATERIAL_section3_part4.md) explains the coverage-first
decision, measured runtime and storage assumptions. Timings vary by machine.

Shared code used across tracks: `section2_neighborhood_cf/user_based/similarity.py` and `ubcf.py`
(raw cosine, mean-centred cosine, Pearson, discounting, prediction; `CandidateBlock` restricts the
neighbour search to one cluster) and `utils/metrics.py`. Section 3 Parts 2–4 use the same
`outside_top_r` function. It ranks positive outside similarities by score, then larger
co-rating count, then smaller user ID.
