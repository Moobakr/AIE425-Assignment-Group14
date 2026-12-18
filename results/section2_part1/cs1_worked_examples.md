Group 14 | Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

# CS1 worked examples (target users with the largest neighbour-list changes)
Similarities use training ratings only (train_full). Every number in the calculation blocks is computed in plain Python and asserted equal to the fast matrix implementation.

## Target user 557: Mean-centered cosine vs Pearson
Only 0 of the 10 neighbours are common to the two lists (100% replaced); same top-1 neighbour: False.

### Top-10 neighbour lists (neighbour id, similarity, co-rated movies)

| rank | Raw cosine | Mean-centered cosine | Pearson |
|---|---|---|---|
| 1 | 769 (1.000, n=4) | 983 (1.000, n=4) | 375 (1.000, n=4) |
| 2 | 983 (1.000, n=4) | 2334 (1.000, n=4) | 769 (1.000, n=4) |
| 3 | 2334 (1.000, n=4) | 4405 (1.000, n=4) | 1190 (1.000, n=4) |
| 4 | 2452 (1.000, n=4) | 1239 (1.000, n=3) | 1886 (1.000, n=4) |
| 5 | 3956 (1.000, n=4) | 1744 (1.000, n=3) | 2387 (1.000, n=4) |
| 6 | 4405 (1.000, n=4) | 2241 (1.000, n=3) | 2452 (1.000, n=4) |
| 7 | 167 (1.000, n=3) | 3921 (1.000, n=3) | 2961 (1.000, n=4) |
| 8 | 213 (1.000, n=3) | 3988 (1.000, n=3) | 3956 (1.000, n=4) |
| 9 | 1239 (1.000, n=3) | 5028 (1.000, n=3) | 4175 (1.000, n=4) |
| 10 | 1432 (1.000, n=3) | 5372 (1.000, n=3) | 4228 (1.000, n=4) |

### Rank of the compared neighbours under each method (blank = not a positive eligible neighbour)

| neighbour | Raw cosine rank | Mean-centered cosine rank | Pearson rank |
|---|---|---|---|
| 983 | 2 | 1 |  |
| 2334 | 3 | 2 |  |
| 4405 | 6 | 3 |  |
| 375 | 88 | 118 | 1 |
| 769 | 1 | 76 | 2 |
| 1190 | 89 | 86 | 3 |

### Calculations for the best neighbour of each method

**Target 557 vs candidate 983** - co-rated movies |P| = 4
- mean_u (all training ratings of 557) = 3.8696;  mean_v (all of 983) = 4.1429
- mean over the co-rated movies only:  u = 4.0000,  v = 5.0000

| movie | r_u | r_v | MCS: r_u-mean_u | MCS: r_v-mean_v | PCC: r_u-mean_P(u) | PCC: r_v-mean_P(v) |
|---|---|---|---|---|---|---|
| 1198 | 4 | 5 | +0.130 | +0.857 | +0.000 | +0.000 |
| 1270 | 4 | 5 | +0.130 | +0.857 | +0.000 | +0.000 |
| 1374 | 4 | 5 | +0.130 | +0.857 | +0.000 | +0.000 |
| 3527 | 4 | 5 | +0.130 | +0.857 | +0.000 | +0.000 |

- raw cosine = 80.000 / ( sqrt(64.000) * sqrt(100.000) ) = **1.0000**
- MCS        = 0.447 / ( sqrt(0.068) * sqrt(2.939) ) = **1.0000**
- Pearson    = 0.000 / ( sqrt(0.000) * sqrt(0.000) ) = **nan**


**Target 557 vs candidate 375** - co-rated movies |P| = 4
- mean_u (all training ratings of 557) = 3.8696;  mean_v (all of 375) = 4.1250
- mean over the co-rated movies only:  u = 4.2500,  v = 4.2500

| movie | r_u | r_v | MCS: r_u-mean_u | MCS: r_v-mean_v | PCC: r_u-mean_P(u) | PCC: r_v-mean_P(v) |
|---|---|---|---|---|---|---|
| 589 | 5 | 5 | +1.130 | +0.875 | +0.750 | +0.750 |
| 924 | 3 | 3 | -0.870 | -1.125 | -1.250 | -1.250 |
| 1196 | 4 | 4 | +0.130 | -0.125 | -0.250 | -0.250 |
| 1210 | 5 | 5 | +1.130 | +0.875 | +0.750 | +0.750 |

- raw cosine = 75.000 / ( sqrt(75.000) * sqrt(75.000) ) = **1.0000**
- MCS        = 2.940 / ( sqrt(3.329) * sqrt(2.812) ) = **0.9609**
- Pearson    = 2.750 / ( sqrt(2.750) * sqrt(2.750) ) = **1.0000**


## Target user 2660: Mean-centered cosine vs Pearson
Only 0 of the 10 neighbours are common to the two lists (100% replaced); same top-1 neighbour: False.

### Top-10 neighbour lists (neighbour id, similarity, co-rated movies)

| rank | Raw cosine | Mean-centered cosine | Pearson |
|---|---|---|---|
| 1 | 2025 (1.000, n=4) | 2025 (1.000, n=4) | 2219 (1.000, n=7) |
| 2 | 2585 (1.000, n=4) | 4841 (1.000, n=4) | 4509 (1.000, n=6) |
| 3 | 3598 (1.000, n=4) | 121 (1.000, n=3) | 2374 (1.000, n=5) |
| 4 | 4841 (1.000, n=4) | 215 (1.000, n=3) | 277 (1.000, n=4) |
| 5 | 100 (1.000, n=3) | 1344 (1.000, n=3) | 926 (1.000, n=4) |
| 6 | 121 (1.000, n=3) | 2281 (1.000, n=3) | 965 (1.000, n=4) |
| 7 | 215 (1.000, n=3) | 2749 (1.000, n=3) | 2410 (1.000, n=4) |
| 8 | 324 (1.000, n=3) | 3511 (1.000, n=3) | 2585 (1.000, n=4) |
| 9 | 440 (1.000, n=3) | 5118 (1.000, n=3) | 2661 (1.000, n=4) |
| 10 | 1231 (1.000, n=3) | 5231 (1.000, n=3) | 2832 (1.000, n=4) |

### Rank of the compared neighbours under each method (blank = not a positive eligible neighbour)

| neighbour | Raw cosine rank | Mean-centered cosine rank | Pearson rank |
|---|---|---|---|
| 2025 | 1 | 1 |  |
| 4841 | 4 | 2 |  |
| 121 | 6 | 3 |  |
| 2219 | 214 | 818 | 1 |
| 4509 | 208 | 660 | 2 |
| 2374 | 210 | 485 | 3 |

### Calculations for the best neighbour of each method

**Target 2660 vs candidate 2025** - co-rated movies |P| = 4
- mean_u (all training ratings of 2660) = 3.7027;  mean_v (all of 2025) = 3.7879
- mean over the co-rated movies only:  u = 4.0000,  v = 5.0000

| movie | r_u | r_v | MCS: r_u-mean_u | MCS: r_v-mean_v | PCC: r_u-mean_P(u) | PCC: r_v-mean_P(v) |
|---|---|---|---|---|---|---|
| 356 | 4 | 5 | +0.297 | +1.212 | +0.000 | +0.000 |
| 858 | 4 | 5 | +0.297 | +1.212 | +0.000 | +0.000 |
| 969 | 4 | 5 | +0.297 | +1.212 | +0.000 | +0.000 |
| 1210 | 4 | 5 | +0.297 | +1.212 | +0.000 | +0.000 |

- raw cosine = 80.000 / ( sqrt(64.000) * sqrt(100.000) ) = **1.0000**
- MCS        = 1.441 / ( sqrt(0.354) * sqrt(5.877) ) = **1.0000**
- Pearson    = 0.000 / ( sqrt(0.000) * sqrt(0.000) ) = **nan**


**Target 2660 vs candidate 2219** - co-rated movies |P| = 7
- mean_u (all training ratings of 2660) = 3.7027;  mean_v (all of 2219) = 3.6928
- mean over the co-rated movies only:  u = 3.2857,  v = 4.2857

| movie | r_u | r_v | MCS: r_u-mean_u | MCS: r_v-mean_v | PCC: r_u-mean_P(u) | PCC: r_v-mean_P(v) |
|---|---|---|---|---|---|---|
| 7 | 4 | 5 | +0.297 | +1.307 | +0.714 | +0.714 |
| 11 | 4 | 5 | +0.297 | +1.307 | +0.714 | +0.714 |
| 356 | 4 | 5 | +0.297 | +1.307 | +0.714 | +0.714 |
| 357 | 2 | 3 | -1.703 | -0.693 | -1.286 | -1.286 |
| 605 | 3 | 4 | -0.703 | +0.307 | -0.286 | -0.286 |
| 858 | 4 | 5 | +0.297 | +1.307 | +0.714 | +0.714 |
| 2291 | 2 | 3 | -1.703 | -0.693 | -1.286 | -1.286 |

- raw cosine = 104.000 / ( sqrt(81.000) * sqrt(134.000) ) = **0.9982**
- MCS        = 3.698 / ( sqrt(6.646) * sqrt(7.890) ) = **0.5107**
- Pearson    = 5.429 / ( sqrt(5.429) * sqrt(5.429) ) = **1.0000**
