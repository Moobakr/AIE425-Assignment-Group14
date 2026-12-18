# Section 2 Part 1 - report material (Track C: kareem osama, 222101196)
Every number below was produced by the scripts in `section2_neighborhood_cf/` and is stored in the CSV/MD files named in brackets.
Setting: MovieLens 1M, 30 target users (10 low / 10 medium / 10 high activity), 1,239 test pairs (final, fit on the 80% training set)
and 972 validation pairs (fit on the 64% set). The small sample (30 users) means differences of a few hundredths in MAE/RMSE are not
strong evidence; effects reported as "clear" are the larger ones.

## 1. Equations used
Let P = movies rated by both the target u and candidate v, n = |P| (n >= 2 required, otherwise undefined).
* Raw cosine: `sum_P r_ui r_vi / ( sqrt(sum_P r_ui^2) sqrt(sum_P r_vi^2) )`
* Mean-centered cosine (MCS): same formula with r replaced by `r - mean_user` (mean over ALL the user's training ratings)
* Pearson: same formula with r replaced by `r - mean_P` (mean over the co-rated movies only, separately for u and v)
* Discount: `DS = sim x min(n, beta)/beta`
* Prediction (k most similar positive-similarity users who rated item i): cosine `sum s r_vi / sum s`; MCS and Pearson `mean_u + sum s (r_vi - mean_v) / sum s`; clipped to [1, 5]
* Undefined (n < 2, zero variance, zero denominator) -> NaN, excluded; never converted to 0. No neighbour -> no prediction.
Validation of the code: matches Lecture 6/8 example (cosine, MCS, discount) and a brute-force implementation on 4,292 real pairs (max difference 1.5e-14). The lecture's Pearson numbers for users 2 and 5 (0.916, -0.817) centre the target by its full mean, contradicting the lecture's own definition; the definition gives 0.971 and -0.866 (hand-checked, see `test_similarity.py`).

## 2. Case study 1 - ranking reversal  [cs1_*]
| Method (k=10, no discount) | Test MAE | Test RMSE | Coverage | Val MAE | Val RMSE |
|---|---|---|---|---|---|
| Raw cosine | 0.81 | 1.03 | 100% (1239/1239) | 0.80 | 1.04 |
| Mean-centered cosine | 0.74 | 0.95 | 100% | 0.75 | 0.98 |
| Pearson | 0.74 | 0.95 | 100% | 0.76 | 0.98 |
All three methods predicted all pairs, so the "own predicted" and "common" subsets are identical.
Top-10 lists (global, positive, |P| >= 2): the lists of two methods share on average 3.0 of 10 neighbours (cosine vs MCS), 2.7 (cosine vs Pearson) and 0.2 (MCS vs Pearson). 87 of the 90 (target, method-pair) cases share <= 5 of 10 neighbours (the criterion for "substantial change") [cs1_neighbor_overlap_all.csv, cs1_ranking_reversal_cases.csv]. Two fully worked targets (557 and 2660) with ratings, centering, sums, similarities and ranks are in `cs1_worked_examples.md`. In target 557's list, many neighbours have similarity exactly 1.000 on only 3-4 co-rated movies, and its top MCS neighbour has a Pearson of NaN (zero variance on the 4 shared movies).
Reading: the mean-centered methods are clearly more accurate than raw cosine (MAE -0.07, RMSE -0.08); MCS and Pearson are essentially tied (differences 0.001).

## 3. Case study 2 - discount factor  [cs2_*, best_config.json]
Overlap check: median |P| = 12 (5th/95th percentile 3 / 69) over 149,999 target-candidate pairs; 15%, 41%, 67%, 87% of pairs have |P| below beta = 5, 10, 20, 40. The undiscounted top-10 neighbours have median |P| of 3-4 and 98.7-99.7% have |P| < 10. So all four betas are meaningful.
Neighbours replaced by discounting (mean % of the top-10): beta 5: cosine 78.7, MCS 93.0, Pearson 72.0; beta 10: 98.7 for all; beta 20 and 40: 100.
Selection rule: lowest validation RMSE over identical validation pairs (ties: MAE, smaller beta), k = 10. Result: beta = 20 for all three measures.
| Test (k=10) | no discount MAE / RMSE | beta=20 MAE / RMSE |
|---|---|---|
| Raw cosine | 0.81 / 1.03 | 0.80 / 1.03 |
| MCS | 0.74 / 0.95 | 0.70 / 0.91 |
| Pearson | 0.74 / 0.95 | 0.71 / 0.93 |
Coverage stays 100% for every beta because DS only rescales positive similarities by a positive factor.
Individual pairs: for MCS, see `cs2_examples.md` (top-5 improved and worsened pairs with neighbours before/after). For raw cosine 608 pairs improved and 599 worsened, mean error change +0.011: individual predictions move both ways; the average effect is small for cosine and clear for MCS/Pearson.
Negative/undefined similarities [cs2_negative_similarity.csv]: of 181,170 target-candidate pairs, 18,304 are undefined (|P| < 2); zero-variance/zero-denominator NaN: 191 (MCS) and 12,867 (Pearson). Raw cosine is never negative (all ratings are positive). Negative similarities: 48,302 (MCS), 45,318 (Pearson). Discounting never changed a sign (0 flips). Handling: negatives and NaN are excluded from neighbour selection and prediction; the top-10 lists contain only positive values.

## 4. Case study 3 - neighbourhood size  [cs3_*]
Each measure at its selected beta (20). k chosen on validation by a rule fixed in advance: smallest k whose validation RMSE is within 0.5% of the best.
| Measure (beta=20) | k=5 RMSE | k=10 | k=20 | k=40 | chosen k | test MAE / RMSE at chosen k | coverage |
|---|---|---|---|---|---|---|---|
| Raw cosine | 1.050 | 1.027 | 1.002 | 0.992 | 10 | 0.80 / 1.03 | 100% |
| MCS | 0.963 | 0.907 | 0.896 | 0.891 | 40 | 0.69 / 0.89 | 100% |
| Pearson | 0.974 | 0.927 | 0.909 | 0.896 | 40 | 0.69 / 0.90 | 100% |
(test RMSE by k; validation chose k = 10 for cosine because its validation curve is flat/noisy from 10 to 40.) k = 40 is the largest tested value, so the optimum could lie beyond it.
Users for whom more neighbours hurt (test MAE): MCS 3 users worse from k=5 to 40 and 11 worse from k=10 to 40 (e.g. user 990: 0.972 -> 1.076; user 2711: 0.533 at k=10 -> 0.627 at k=40); cosine 7 and 11, with 4 users whose MAE rises at every step; Pearson 4 and 8. List: `cs3_users_worse_with_larger_k.csv`.
Evidence: because neighbours are chosen among users who rated the item, k neighbours were almost always found (MCS at k=40: mean 39.8 used; 1.4% of pairs had fewer than 40). But if a fixed per-user list of the k most similar users were used instead, only about 15% of them would have rated the target movie (`cs3_evidence_by_k.csv`). So more neighbours give more evidence only because candidates are chosen per item, and the extra neighbours are lower-similarity users.
Recommendation: MCS, beta = 20, k = 40 (test MAE 0.69, RMSE 0.89, coverage 100%). Trade-off: k = 10 costs about 0.015 more RMSE (0.907 vs 0.891); MCS and Pearson are practically tied.

## 5. Answers to the questions (with the evidence)
**Q2.1** Yes. Raw cosine of positive ratings is high whenever two rating vectors point in a similar direction, even if the users disagree about which movies are better than their average. Example: u = (5,4,5,4), v = (4,5,4,5): cosine 80/82 = 0.976, Pearson = -1 (deviations from the common means are exactly opposite). In the data: 3,861 target-candidate pairs have cosine >= 0.95 and Pearson <= -0.5 (200 with |P| >= 10); e.g. target 2660 vs 1525, |P| = 7, cosine 0.985, Pearson -1.000 [q2_evidence.md].
**Q2.2** No. MCS has the smaller error on 54.9% of test pairs, but raw cosine has the lower per-user MAE for 14 of 30 target users (6/10 low-activity, 5/10 medium, 3/10 high). Possible reasons (not tested separately): the full-history mean of a user with few ratings is a noisy baseline for the movies in question; centering can amplify noise in neighbours' deviations; and with very small overlaps centered similarities become extreme (|sim| = 1 on 3-4 movies). Overall the centered methods are still clearly better on average (MAE 0.74 vs 0.81).
**Q2.3** Yes, mathematically; no exact case in this data. If all selected neighbours have the same deviation (r_vi - mean_v), or only one neighbour rated the item, the prediction equals mean_u + that deviation for any positive weights, so the ranking can change freely. Example: deviations (+1, +1), weights (0.9, 0.2) or (0.3, 0.8) both give mean_u + 1. In the data, MCS and Pearson neighbour lists differ in all 1,239 pairs, and none gave exactly the same prediction, but 18.0% of pairs differ by < 0.05 and 34.6% by < 0.10 (median difference 0.157).
**Q2.4 / Q2.8** (identical wording in the specification, one answer) Yes. DS multiplies by DF in (0, 1], so a negative similarity moves toward zero: its numerical value increases but its absolute value shrinks (-0.8 with |P| = 4 and beta = 10 becomes -0.32). The sign never flips (0 of all cases). Because only positive similarities are neighbours, discounting never admits a dissimilar user. The ranking reversal in `q2_evidence.md` is separate from the single-neighbor example in `cs2_negative_example.csv`. It can change the order among negative values: for target 557, candidate 31 (Pearson -1.000, |P| = 3) is more negative than candidate 830 (-0.449, |P| = 20) before discounting, but after beta = 20 they are -0.150 and -0.449, so the order reverses. It also shrinks the mean negative similarity from -0.29 to -0.10 (MCS, beta = 20).
**Q2.5** A larger beta lowers the weight of low-overlap neighbours; if the method also requires neighbours with |P| >= beta (supplementary "hard" variant), items rated only by low-overlap similar users lose all neighbours. With the DS rule as specified coverage stayed 100% in our data. With the hard variant test coverage fell to 94.8% (cosine) / 94.8% (MCS, Pearson) at beta = 40 and 88.8-89.5% on validation. Accuracy sometimes improves while coverage falls, so methods with different coverage must not be ranked by error alone.
**Q2.6** Possible, and partly seen. Validation chose beta = 20 for all three measures, but the best beta on the test set was 40 for cosine and Pearson and 20 for MCS (e.g. cosine test RMSE 1.027 at 20 vs 1.019 at 40). The differences are small and 30 target users is a small sample, so we do not claim the optimum truly differs; reasons it could: the measures have different value distributions (Pearson is exactly +-1 for any |P| = 2 pair and is undefined for constant vectors, so it is noisier at small overlap) and respond differently to shrinkage.
**Q2.7** Yes. Real example (MCS, beta = 20, target 4369, movie 3473): neighbour 3211 has similarity 0.716 with |P| = 8, neighbour 1897 has 0.492 with |P| = 20. After discounting 3211 becomes 0.286 and 1897 stays 0.492, so the lower-similarity neighbour now ranks higher; its weight share among the 10 neighbours rises from 0.104 to 0.221. Constructed: A (sim 0.90, |P| = 3) and B (0.60, |P| = 40), beta = 20: DS(A) = 0.135, DS(B) = 0.60; B's weight goes from 40% to 82%.

## 6. Limitations to state honestly
30 target users / 1,239 test pairs; k = 40 is the edge of the tested grid; beta chosen on a validation split that uses a smaller training matrix (64%) than the final setting (80%); the "hard" variant is supplementary and not part of the specified DS rule; no statistical significance tests were run.

## 7. Suggested AI-assistance acknowledgement
"Claude (Anthropic) was used to explain the course methods, help design and write the Python code for the user-based CF experiments, and review the results. All experiments were run by the author, who is responsible for the code and its interpretation."
