Group 14 | Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

# Evidence for Q2.1 - Q2.8 (all numbers produced by question_evidence.py / earlier scripts)

## Q2.1  raw cosine near +1 but Pearson strongly negative
Target-candidate pairs (30 targets x all users, train_full) with cosine >= 0.95 AND Pearson <= -0.5: 3861 pairs with |P|>=2, 1319 with |P|>=5, 200 with |P|>=10.

- target 2660, candidate 1525: |P|=7, cosine=0.9848, Pearson=-1.0000
  - target ratings on co-rated movies: [4, 4, 4, 3, 4, 4, 4]
  - candidate ratings:               [4, 4, 4, 5, 4, 4, 4]
- target 3937, candidate 4190: |P|=6, cosine=0.9683, Pearson=-1.0000
  - target ratings on co-rated movies: [5, 5, 4, 4, 5, 4]
  - candidate ratings:               [3, 3, 4, 4, 3, 4]
- target 5885, candidate 4813: |P|=6, cosine=0.9592, Pearson=-1.0000
  - target ratings on co-rated movies: [4, 5, 4, 3, 4, 4]
  - candidate ratings:               [4, 3, 4, 5, 4, 4]

Constructed example: u=[5, 4, 5, 4], v=[4, 5, 4, 5]: cosine = 80/82 = 0.9756; centred on the common means (4.5 and 4.5): deviations (+.5,-.5,+.5,-.5) and (-.5,+.5,-.5,+.5) -> Pearson = -1.

## Q2.2  does mean-centering always improve accuracy?
Per-pair test errors (k=10, no discount): MCS has the smaller error on 54.9% of pairs, raw cosine on 45.0%.
Per-user MAE: raw cosine beats MCS for 14 of 30 target users, beats Pearson for 11 of 30.

Users where raw cosine has the LOWER MAE than MCS:

| user | activity | n_test | MAE cosine | MAE MCS | user mean | user std |
|---|---|---|---|---|---|---|
| 557 | low | 12 | 0.467 | 0.498 | 3.87 | 0.75 |
| 2660 | low | 10 | 0.820 | 0.932 | 3.70 | 1.02 |
| 3937 | low | 16 | 0.494 | 0.733 | 4.37 | 0.84 |
| 3975 | low | 14 | 0.665 | 0.674 | 3.73 | 0.82 |
| 4369 | low | 12 | 0.767 | 0.834 | 3.81 | 0.97 |
| 4709 | low | 16 | 0.800 | 1.048 | 3.42 | 1.01 |
| 990 | medium | 14 | 0.914 | 1.027 | 3.56 | 0.92 |
| 1464 | medium | 20 | 0.430 | 0.482 | 3.68 | 0.78 |
| 1688 | medium | 36 | 0.903 | 0.955 | 3.44 | 1.49 |
| 2947 | medium | 32 | 0.703 | 0.732 | 3.70 | 0.91 |
| 5885 | medium | 20 | 0.515 | 0.542 | 4.07 | 0.85 |
| 409 | high | 56 | 0.459 | 0.492 | 3.92 | 0.76 |
| 929 | high | 76 | 0.843 | 0.871 | 3.71 | 1.17 |
| 5046 | high | 180 | 0.880 | 0.902 | 3.65 | 1.17 |

Users where raw cosine beats MCS, by activity group: high: 3/10, low: 6/10, medium: 5/10.

Mean user rating std: users where cosine wins 0.962 vs others 0.983; mean user average: 3.760 vs 3.622.

## Q2.3  different neighbour ranking, same predicted rating?
MCS vs Pearson (k=10, no discount): in 1239 of 1239 test pairs the neighbour lists differ in members or order; in 0 of them the two predictions are identical (|difference| < 1e-9). Reasons: {'single neighbour': 0, 'identical neighbour deviations': 0, 'other': 0}.
Absolute prediction difference MCS vs Pearson over these pairs: median 0.157, 18.0% below 0.05, 34.6% below 0.10, max 1.115. So exact equality is a mathematical possibility, not an event seen in this data; practically unchanged predictions are common.

Constructed example: target mean 3.0. Two neighbours both rated the item 1.0 above their own mean (deviation +1). Weights (0.9, 0.2) or (0.3, 0.8) give pred = 3 + (0.9*1+0.2*1)/(0.9+0.2) = 4 and 3 + (0.3+0.8)/(1.1) = 4: the weights change, the ranking of the two neighbours reverses, the prediction does not. A single neighbour gives pred = mean_u + (r_vi - mean_v) for any positive similarity (weight cancels).

## Q2.4 / Q2.8  discounting a negative similarity
DS = sim * min(|P|,beta)/beta with 0 < DF <= 1 never changes the sign: sign flips observed = 0. For sim<0 it moves the NUMBER up toward 0 (e.g. -0.8 with |P|=4, beta=10 -> -0.32) while reducing |sim|.

                                             0       1       2
method                                  cosine     mcs     pcc
candidates                              181170  181170  181170
undefined_fewer_than_2_corated           18304   18304   18304
undefined_zero_variance_or_denominator       0     191   12867
positive                                162866  114133   99297
negative                                     0   48302   45318
exactly_zero                                 0     240    5384
sign_flips_after_discount                    0       0       0
mean_negative_similarity_before            NaN  -0.293  -0.332
pct_negative_with_overlap_below_5          NaN   28.56   19.71
mean_negative_similarity_after_beta_5      NaN   -0.23  -0.275
pct_negative_with_overlap_below_10         NaN  57.466  50.143
mean_negative_similarity_after_beta_10     NaN  -0.162  -0.197
pct_negative_with_overlap_below_20         NaN  82.055  78.571
mean_negative_similarity_after_beta_20     NaN  -0.099  -0.122
pct_negative_with_overlap_below_40         NaN  95.433  94.534
mean_negative_similarity_after_beta_40     NaN  -0.054  -0.067

Example from the data (Pearson, strongest negative with small overlap):
 target_user  candidate  pearson  n_common  discounted_beta_5  discounted_beta_10  discounted_beta_20  discounted_beta_40
         557         80     -1.0         3               -0.6                -0.3               -0.15              -0.075

Ranking effect (target 557): candidate 31 has Pearson -1.000 (|P|=3), candidate 830 has -0.449 (|P|=20). Before discounting 31 is the MORE negative one; with beta=20 the values become -0.150 and -0.449, so the order reverses. Because only positive similarities are selected as neighbours, this changes which users count as 'most dissimilar' but never puts a negatively similar user into a neighbourhood.

## Q2.5  can a larger beta reduce coverage?
Test coverage (%) by beta. mode=discount is the assignment's DS = sim*DF (primary); mode=hard is a supplementary variant that drops neighbours with |P| < beta:

beta                10     20      40      5   none
method mode                                        
cosine discount  100.0  100.0  100.00  100.0  100.0
       hard      100.0  100.0   94.83  100.0    NaN
mcs    discount  100.0  100.0  100.00  100.0  100.0
       hard      100.0  100.0   94.75  100.0    NaN
pcc    discount  100.0  100.0  100.00  100.0  100.0
       hard      100.0  100.0   94.75  100.0    NaN

## Q2.6  does the optimal beta differ between measures?
Validation and test RMSE (identical pairs, k=10) by beta; the validation optimum is the selected beta:

beta                10      20      40       5
setting method                                
test    cosine  1.0368  1.0271  1.0193  1.0294
        mcs     0.9255  0.9065  0.9112  0.9364
        pcc     0.9418  0.9268  0.9230  0.9465
val     cosine  1.0264  1.0038  1.0234  1.0344
        mcs     0.9557  0.9455  0.9488  0.9627
        pcc     0.9645  0.9594  0.9638  0.9670

Best beta by val RMSE: {'cosine': 20, 'mcs': 20, 'pcc': 20}
Best beta by test RMSE: {'cosine': 40, 'mcs': 20, 'pcc': 40}

## Q2.7  a lower-similarity neighbour becoming more influential after discounting
Real example (MCS, beta=20, target 4369, movie 3473): neighbour 1897 has similarity 0.492 with |P|=20; neighbour 3211 has the HIGHER similarity 0.716 but only |P|=8. After discounting: 1897 -> 0.492, 3211 -> 0.286, so 1897 now ranks above 3211. Influence (weight share sim/sum sim among the 10 neighbours) of neighbour 1897: 0.104 before -> 0.221 after.

Constructed: A: sim 0.90, |P|=3; B: sim 0.60, |P|=40; beta=20 -> DS(A)=0.90*3/20=0.135, DS(B)=0.60*1=0.60. A had 60% of the weight (0.9/1.5) before, 18% (0.135/0.735) after; B went from 40% to 82%.
