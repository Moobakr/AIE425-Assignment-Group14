# Section 3 Part 1 · Clustering quality and recommendation quality
Group 14 · Kareem Osama (222101196) · Track C

For each user we used only training observations to calculate the mean rating,
ln(1 + rating count) and population standard deviation. For each feature we subtracted
its training mean and divided by its population standard deviation. K-means assigns
users to the nearest centroid by Euclidean distance, then replaces each centroid with
the mean of its members. We kept the lowest WCSS of ten seeded starts for each K
(seed 425). WCSS sums squared distances to assigned centroids.

For each user, a is mean distance to other members and b is the smallest mean distance
to another cluster. Silhouette is (b − a)/max(a,b), with zero for a singleton.
We evaluated all 6,040 users. These distances measure similarity of rating habits.

## Selection and profiles

The elbow plot shows WCSS falling from 6,821.59 at K=5 to 3,503.58 at K=15 and
1,637.38 at K=50. After normalizing both axes, K=15 has the largest downward
distance from the line joining the endpoints. Silhouette favors K=5. We kept
K=15 because it has the highest silhouette among configurations at or beyond the
elbow, allowing smaller search spaces while keeping silhouette at 0.233.
This is a granularity choice made from training features. It does not optimize test error.

The size plot shows 165–640 users per selected cluster. Cluster 10 is generous
(mean 4.34) and light (median 31 ratings), cluster 12 is stricter (3.47, median
31.5) and cluster 11 is more active (3.84, median 278.5). All 15 descriptions are
in cs31_cluster_profiles_selectedK.csv. The uneven sizes make search cost depend
on the target's cluster.

## Analytical questions

**Q3.1.** The highest silhouette does not guarantee the best predictions. K=5
happened to lead the tested strict models on both silhouette (0.250) and full-subset
RMSE (0.9031). The ordering already reverses between K=10 and K=15. Their silhouettes
are 0.239 and 0.233, but RMSE on the same 1,156 Part 3 requests is 0.8985 and 0.8883,
respectively. The clustered-versus-global plot compares each K with global CF on
that K's shared subset. For the fixed cross-K comparison use T5_6_9_online_measured.csv.

**Q3.2.** Yes. Users 990 and 6037 have training means 3.56 and 3.72 and both
belong to cluster 14. Their Pearson correlation is −0.811 across ten common films.
They can have similar activity and spread while disagreeing about which films deserve
above-average scores. See cs31_negative_pearson_example.json.

**Q3.3.** A mean discards movie identity. Swapping a user's highest and lowest
ratings preserves all three clustering features while reversing preferences on those
movies. In Section 1, users 1008 and 2550 have means of 3.750 and 3.726 yet
Pearson correlation −0.905. Adding activity and spread still leaves this ambiguity.

**Q3.4.** Compactness alone is insufficient. The selected clusters retained only
7.33% of global top-ten neighbors on average. At K=15, strict CF predicted 1,223
of 1,239 requests. On those same 1,223 requests its RMSE was 0.9161 against
0.8860 globally, using identical MCS, β=20 and k=40. Cluster 2 covered only
72.41% of 29 requests. Small per-cluster samples make precise rankings unreliable.
The limited information in the three rating features explains why a well-separated cluster can still lack
neighbors who rated a specific movie.
