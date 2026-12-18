# Section 3 Part 2 · The missing neighbor problem
Group 14 · Mohamed AbuBakr Ali (222101295) · Track B

Rank eligible users by positive discounted MCS (β=20). NP@10 equals the number
of global top-ten neighbors in the target's own cluster divided by ten. The global
list measures preservation. Each prediction uses up to 40 eligible users who rated
the requested item. Strict CF restricts the search to the target's cluster.
Relaxation adds up to R outside users ranked by discounted similarity. Finding
them requires a global search before serving predictions.

## Matched errors and the five lowest-preservation users

The M4 plot shows 17 of 30 users at zero preservation and an overall mean of
7.33%. We break ties by preservation at 40, then by user ID. M5 and M6 give
the following errors on requests predicted by every user-based variant.

| User | Matched requests | Global MAE | Strict MAE | Change |
|---|---:|---:|---:|---:|
| 557 | 11 | 0.482 | 0.571 | +0.090 |
| 1926 | 112 | 0.635 | 0.654 | +0.019 |
| 2660 | 10 | 0.648 | 0.728 | +0.080 |
| 2711 | 10 | 0.627 | 0.794 | +0.167 |
| 3106 | 12 | 0.796 | 1.098 | +0.302 |

All five lost their entire global top ten but the error increases differ greatly.
For user 557 strict CF also missed one request. For movie 356 it improved absolute
error from 0.494 to 0.173, while for movie 541 error rose from 0.224 to 0.586.
This illustrates why an average does not predict the direction of every change.

The M7 plot compares each user's strict minus global MAE on the same requests.
Across 1,223 matched pairs, the 30 user-level differences have Pearson correlation
−0.248 and Spearman correlation −0.252 with NP@10. Mean increases were 0.0634 for
zero preservation and 0.0120 for positive preservation. This weak association
does not establish causation. The full-subset MAEs remain in M3_M4 for comparison.

## Analytical questions

**Q3.5.** Yes. Target 557 belongs to cluster 1 and neighbor 746 belongs to cluster
7. Their discounted score of 0.6935 exceeds every defined inside score, whose
median is 0.0574. The two users share 20 films. K-means uses summary features
and never compares their movie-by-movie agreement.

**Q3.6.** Removing 80% of candidates while preserving 40% of the top ten leaves
four original neighbors. Whether they can rate the requested movies matters more
than the count alone. At K=15 strict search removed 93.01% of candidates but
lost 16 predictions and increased matched RMSE from 0.8860 to 0.9161. That
trade-off is unattractive when coverage takes priority and there is no fallback.

**Q3.7.** No. The M9 comparison shows that restoring outside candidates can
increase coverage while changing the weighted average in either direction.
With R=5, matched MAE rose from 0.7067 to 0.7089. R=10 and R=20 both recovered
the entire global top ten but their matched MAEs differ (0.7049 and 0.6972).
The extra candidates can contribute to the larger item-specific neighborhood.
Q37_user_changes.csv shows that R=20 improved 18 users and worsened 12 on
identical requests. Comparing each model's own predictions gives 16 and 14,
because the relaxed method answers 13 additional requests. R=20 requires 600
more online comparisons than strict search for the batch, plus offline discovery.

**Q3.8.** The Q38 plot shows mean preservation falling from 23.67% at K=5
to 3.33% at K=50. The number of users retaining nobody grows from 11 to 24.
Smaller clusters leave fewer opportunities to retain a useful user. Since each
K is fitted separately, no individual user's preservation must decrease monotonically.
