# Section 3 Part 4 | Final engineering decision
Group 14 · Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

**Recommend global user CF with mean-centered cosine, β = 20 and k = 40.** It answered 1,239 of 1,239 requests. On the 1,138 pairs every model predicted, its RMSE was 0.8671.

We prioritize the number of answered requests, then shared-pair RMSE, MAE and finally online comparisons. This assumes the service can afford global search for this workload. No latency or memory limit was specified. The decision compares previously fitted configurations on the fixed test set. It is descriptive and needs fresh data for an independent deployment estimate.

## R9 | Same requests, same machine

| Model | Predicted | Coverage | MAE | RMSE | Shared MAE | Shared RMSE | Comparisons | Online ms | MiB | Principal limitation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| global user CF | 1,239 | 100.00% | 0.6912 | 0.8912 | 0.6751 | 0.8671 | 181,170 | 167.6 | 278.33 | All users searched per target. A dense table grows quadratically. |
| strict clusters K=15 | 1,223 | 98.71% | 0.7067 | 0.9161 | 0.6915 | 0.8917 | 12,657 | 37.7 | 20.36 | Excludes useful users outside the cluster and can leave requests unanswered. |
| relaxed K=15, R=5 | 1,230 | 99.27% | 0.7122 | 0.9211 | 0.6939 | 0.8932 | 12,807 | 38.7 | 20.82 | Global outside-neighbor discovery adds offline work and storage. |
| relaxed K=15, R=10 | 1,232 | 99.44% | 0.7079 | 0.9172 | 0.6917 | 0.8919 | 12,957 | 39.4 | 21.28 | Global outside-neighbor discovery adds offline work and storage. |
| relaxed K=15, R=20 | 1,236 | 99.76% | 0.6989 | 0.9049 | 0.6854 | 0.8820 | 13,257 | 40.0 | 22.20 | Global outside-neighbor discovery adds offline work and storage. |
| global item CF | 1,153 | 93.06% | 0.7013 | 0.9430 | 0.6945 | 0.9334 | 3,001,050 | 2725.9 | 104.79 | Global item lists can miss the user's history. Many distinct items require scoring. |

MAE and RMSE use each method's successful predictions. Shared columns use the intersection across all rows.
All user models use the Section 2 user settings. The item model uses adjusted cosine with β = 40 and k = 40.
K counts clusters and R limits additional users from outside the cluster.

## R10 | Is the cheapest approach the right choice?

For these requests, strict clustering examined 12,657 candidates against 181,170 globally,
a 93.01% reduction. It used 20.36 MiB of estimated
similarity storage against 278.33 MiB globally. Yet it missed 16
requests and its shared RMSE was 0.8917 versus 0.8671.
Those missed ratings matter when the service has no fallback.

relaxed K=15, R=20 answered 13 more requests than strict clustering
for 600 additional online comparisons. It still missed
3 requests. Its online cost assumes a ready list of outside neighbors.
Part 3 summed global and clustered stage medians, excluding outside-list extraction, to estimate 22.15 s of offline work for this approach versus
3.40 s for strict clustering. A service with a tight online budget and infrequent
refreshes could accept that trade-off.

Item CF missed 86 requests and had shared RMSE 0.9334.
The workload contains 30 target users and 810 distinct requested
items. Scoring so many item lists for relatively few users favors user CF. Reusing popular item lists
across a larger audience could change this ranking.

## Measurement and scope

Online time is the sum of the median similarity and prediction stage times over 3 repeats
for the whole batch. It excludes file loading, matrix and candidate block construction, clustering
and outside-neighbor discovery. Counts are directed candidate comparisons, excluding self.
The CSV separately reports theoretical unique offline pairs and earlier Part 3 offline timings.
The item offline timing is blank because no full item table was benchmarked.

Storage assumes dense float64 scores for each global matrix or cluster block, plus an ID and score
per stored outside neighbor for relaxed CF. This estimates persistent storage, excluding working
arrays and temporary global search space. Actual peak RAM can differ.

The measured errors, coverage and runtimes apply to this MovieLens split. Dense storage generally
grows quadratically with the number of users or items. Balanced clusters reduce comparisons,
while partitioning by rating habits can separate users with shared tastes. At larger scale, repeat
the comparison with the actual request mix, cache reuse, refresh frequency and latency budget.
