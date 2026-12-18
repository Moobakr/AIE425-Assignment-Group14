# Section 2 Part 1 - User-based CF (Track C)
Owner: kareem osama (222101196) - AIE425 Group 14

## How to run from the project root in the VS Code terminal

Download MovieLens 1M and extract it as described in the main README before running these commands.
```
pip install -r requirements.txt
python utils/data_prep.py                                  # Once to create the four shared rating splits, seed 425
python section2_neighborhood_cf/user_based/run_section2_part1.py
```
The final command runs the three case studies and writes the results to `results/section2_part1/`.
Running it twice gives identical results (only `cs1_runtime.csv` changes, because it records wall-clock time).
Individual steps can also be run alone, but in this order: `test_similarity.py`, `cs1_similarity_ranking.py`,
`../significance_weighting/user_based_discount.py` (writes `best_config.json`), `cs3_neighborhood_size.py` (adds k, writes `handoff_*`),
`question_evidence.py`.

## Files
| File | What it does |
|---|---|
| `similarity.py` | `RatingMatrix` (sparse train matrix), `similarity_to_all` (raw cosine / MCS / Pearson), `discount` |
| `ubcf.py` | shared core: `Setting`, `top_global` (top-N list), `item_neighbors`, `predict_value`, `run_config`, `score` |
| `test_similarity.py` | checks vs the Lecture 6/8 example and vs a slow pure-Python version on real data |
| `cs1_similarity_ranking.py` | Case study 1: top-10 lists, ranking-reversal cases, 2 worked examples, MAE/RMSE/coverage |
| `../significance_weighting/user_based_discount.py` | Case study 2: discount factor, beta sweep, selection on validation |
| `cs3_neighborhood_size.py` | Case study 3: k sweep, users who get worse, evidence, hand-off files |
| `question_evidence.py` | numerical evidence for Q2.1-Q2.8 |
| `../../utils/metrics.py` | SHARED MAE / RMSE / coverage (NaN = no prediction, never 0) |

## Exact conventions (state these in the report)
* Similarity uses training ratings only; P = movies rated by both users; at least 2 co-rated movies, otherwise **undefined (NaN)**.
* Raw cosine: on the raw ratings of P. MCS: ratings centred by the user's **full training mean**. Pearson: centred by the mean of the **co-rated movies only** (per pair).
* Zero-variance / zero-denominator -> undefined (NaN), never 0. Only **positive** similarities are neighbours.
* Discount: DS = sim x min(|P|, beta) / beta.
* Neighbours of (u, i): the k most similar users **who rated movie i**; k is a maximum. No neighbour -> no prediction (NaN).
* Prediction: raw cosine `sum s*r / sum s`; MCS and Pearson `mean_u + sum s*(r - mean_v) / sum s` (means = full training means). Clipped to [1, 5] before MAE/RMSE.
* Ties: larger similarity, then larger |P|, then smaller user id. No random numbers are used in this part (seed 425 only affects the shared split).
* Validation setting: fit on `train_fit.csv`, evaluate on `val.csv`; final setting: fit on `train_full.csv`, evaluate on `test.csv`. beta and k are chosen on validation only.

## What to send to teammates
See the hand-off section of the chat summary: `utils/metrics.py`, `similarity.py`, `ubcf.py`, and from `results/section2_part1/`:
`best_config.json`, `handoff_best_user_based_predictions_test.csv`, `handoff_mcs_user_based_predictions_test.csv`, `handoff_global_top10_mcs.csv`.

## AI assistance
Claude (Anthropic) was used to help design, write, test and explain this code. The author must be able to explain and reproduce it; acknowledge this in the report's AI-assistance section.
