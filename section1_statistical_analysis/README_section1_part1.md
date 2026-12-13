# Section 1 Part 1 - Rating distribution and user behaviour (Track A, Mohamed Waleed 222101448)

Run from the repo root (needs `dataset/processed/train_full.csv`, numpy, pandas, matplotlib):

    python section1_statistical_analysis/rating_stats.py

Data: `train_full.csv` only (group convention for Section 1 statistics). Runtime: about 10 seconds.
Outputs in `results/section1_part1/`.

| output | task |
|---|---|
| T1_user_stats.csv, T1_item_stats.csv, T1_global_rating_distribution.csv | T1 counts, means, std (ddof=0) per user / item; global distribution |
| summary.json (`T2_density_sparsity`) | T2 density = N_r/(m*n)*100, sparsity = 100 - density |
| T3_rating_distribution.png, summary.json (`T3_shape`) | T3 frequency plot and shape rule (`classify_shape`) |
| T4_popularity_concentration.png, summary.json (`T4_top10pct_items`) | T4 share of ratings for the top 10% most-rated items |
| T5_user_mean_distribution.png, summary.json (`T5_rule`), T1_user_stats.csv (`rater_class`) | T5 strict < mu - 0.5*sigma, generous > mu + 0.5*sigma (mu, sigma of user means) |
| T6_rater_class_summary.csv | T6 proportion and activity of each class |
| T7_activity_vs_mean.png, T7_activity_quintiles.csv, summary.json (`T7_correlations`) | T7 activity vs mean rating (Pearson, Spearman, quintiles) |
| T8_same_mean_users_profile.csv, T8_same_mean_users_pairs.csv | T8 three users with nearly identical means, different histories |
| Q1_2_same_mean_opposite_taste_pairs.csv | Q1.2 same mean, negative Pearson on >= 10 co-rated items |
| Q1_3_items_mean5_few_ratings.csv, Q1_3_items_mean4.3_500plus.csv | Q1.3 reliability of an average (standard error s/sqrt(n)) |

Tunable settings at the top of the file: `CLASS_WIDTH = 0.5`, `SAME_MEAN_TOL = 0.02`, `MIN_CORATED = 10`.
Pearson and raw cosine are written by hand (`pearson`, `raw_cosine`); no ready-made similarity functions.

Hand-off: `T1_user_stats.csv` (user_id, n_ratings, mean_rating, std_rating, rater_class) for other tracks.
