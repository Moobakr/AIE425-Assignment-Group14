# Report material - Section 1 Part 1: Rating Distribution and User Behavior
Track A - Mohamed Waleed (222101448) - Group 14
All numbers come from `section1_statistical_analysis/rating_stats.py` (files in this folder).
Data: `train_full.csv` (800,194 training ratings, seed-425 split), the group convention for Section 1.

## Method
- Per user u: n_u (count), mean r̄_u = (1/n_u)·Σ r_ui, std s_u = √[(1/n_u)·Σ(r_ui − r̄_u)²] (population, ddof = 0). Same per item.
- Density = N_r / (m·n) × 100, Sparsity = 100 − Density. n counts items with at least one rating.
- Shape rule (`classify_shape`, p_s = % of ratings with s stars): U-shaped if p1 > p3 and p5 > p3;
  J-shaped if the peak is at 4 or 5 and p1 > p2 (the low-end spike); otherwise described by its peak.
- Rater classes: μ, σ = mean and population std of all user means.
  strict: r̄_u < μ − 0.5σ; generous: r̄_u > μ + 0.5σ; moderate otherwise.
- Activity vs mean: Pearson r (raw and log10 n_u) and Spearman ρ (Pearson on ranks), plus activity quintiles.
- "Nearly identical" mean = within ±0.02 stars of the median user mean.
- Missing ratings are never filled with 0: every statistic uses observed ratings only.

## Results (R1 dataset profile)
| Quantity | Value |
|---|---|
| Users m / items n / observed ratings N_r | 6,040 / 3,706 / 800,194 |
| Density / sparsity | 3.575% / 96.425% |
| Global mean rating | 3.58 |
| Rating shares 1★…5★ | 5.61% · 10.76% · 26.09% · 34.93% · 22.62% |
| Shape | single peak at 4★, no 1★ spike (1★ < 2★): left-skewed, not a strict J |
| Ratings per user | min 10, median 76, max 1,872 (see T1_user_stats.csv) |
| Top 10% items (371 items, ≥ 588 ratings each) | 44.42% of all ratings |
| Class cut-offs (μ = 3.703, σ = 0.435) | strict < 3.486, generous > 3.920 |
| strict / moderate / generous users | 28.10% / 39.64% / 32.27% |
| Median ratings per user by class | 109 / 79 / 56 |
| Share of all ratings by class | 38.36% / 39.45% / 22.19% |
| Activity vs mean | Pearson −0.239, log-Pearson −0.215, Spearman −0.210 |
| Mean of user means, least → most active quintile | 3.780 → 3.768 → 3.752 → 3.695 → 3.521 |

Figures: `T3_rating_distribution.png`, `T4_popularity_concentration.png`, `T5_user_mean_distribution.png`, `T7_activity_vs_mean.png`.

Interpretation
- T3: ratings are heavily positive (57.5% are 4 or 5 stars) but the low-end spike of a textbook J-curve is absent.
  Raw cosine on positive-only ratings therefore starts high for almost every pair.
- T4: popularity is concentrated (long tail) - 10% of the movies receive 44% of the ratings, so most co-ratings
  happen on the same popular movies and agreement on them carries little information.
- T5/T6: strict users are the most active and supply 38% of all ratings; generous users rate the least.
  Raw cosine can conceal differences in absolute rating levels when users give proportional scores.
- T7: the more a user rates, the lower their average (ρ = −0.21). The effect is weak per user but systematic:
  the most active fifth averages 0.26 stars below the least active fifth.
- T8: users 1344, 3169 and 1015 all average ≈ 3.74. 1344 almost only gives 3–4 (std 0.54), 3169 is polarised
  (14 one-star and 50 five-star ratings, std 1.48), 1015 rated 997 movies. Their item sets barely overlap
  (Jaccard 0.04–0.08) and their Pearson on shared movies is only 0.09–0.43, although raw cosine is 0.95–0.99.

## Analytical questions
**Q1.1 - Does a strongly J-shaped distribution mean users have similar preferences?**
No. The shape describes the pool of all ratings, not how individual users agree. In this data 57.5% of ratings
are 4–5 stars, yet user means range from 1.00 to 4.96 (std 0.435); 6.0% of users average below 3 and 23.8%
above 4. Users with the same mean rate largely different movies (Jaccard 0.04–0.08 in T8) and some disagree
strongly (Q1.2). Self-selection may contribute to this pattern. The histogram alone cannot establish why people chose these movies.

**Q1.2 - Can two users have identical averages but opposite preferences?**
Yes. Among the 237 users whose mean is within ±0.02 of 3.738, 10,874 pairs share ≥ 10 movies;
the most extreme (Q1_2_same_mean_opposite_taste_pairs.csv) are users 1008 and 2550: means 3.750 / 3.726,
10 co-rated movies, Pearson −0.905, yet raw cosine 0.952. Small example: A rates (5, 1, 3) and B rates (1, 5, 3)
on the same three movies - both means are 3, Pearson = −1, raw cosine = 19/35 = 0.54.
Implications for CF: averages (or clusters built on averages) cannot identify neighbours; raw cosine on
positive scales overstates agreement; a mean-centred measure (MCS/Pearson) is needed to see the disagreement.

**Q1.3 - Is a 5.0 average from two users more reliable than 4.3 from 500 users?**
No. All 12 perfect-mean examples in the training data have exactly one observation. Their sample
standard error is undefined. For two hypothetical ratings of 5 and 5, the sample standard deviation
and estimated standard error are both zero. Two identical observations tell us very little about the
variation among future viewers. A third rating of 2 would lower that mean to 4.
The 24 movies averaging about 4.3 with at least 500 ratings have a median estimated standard error
of 0.026 stars. More observations generally stabilize a mean under comparable sampling conditions.
Self-selection can still bias either estimate. Neither average establishes which film any particular
viewer will prefer.

## Diagnostic conclusion (for Section ONE output)
The characteristics most likely to affect later experiments are: (1) 96.4% sparsity, so most user pairs share
few items and similarities rest on small overlaps; (2) a left-skewed distribution concentrated at high positive ratings, which can inflate raw cosine;
(3) systematic rater bias (strict vs generous, and activity-related), which mean-centring must remove;
(4) popularity concentration, so co-ratings are dominated by the same popular movies.
