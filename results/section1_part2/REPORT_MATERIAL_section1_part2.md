# Section 1 Part 2 · Co-rating evidence and similarity reliability
Group 14 · Mohamed AbuBakr Ali (222101295) · Track B

For each of the 30 targets we examined every other training user, giving 181,170 directed pairs.
For users u and v, let P be the intersection of their rated sets. Raw cosine is the dot product
of the two rating vectors on P divided by the product of their norms on P. Jaccard is the
size of P divided by the size of the union. Zero overlap leaves cosine undefined. One positive
rating per vector always gives cosine 1, so the comparison requires at least two common ratings.
Low overlap means 2–5 and high means at least 50. The comparisons use the same targets on each side.
For ties we use IDs, and for the growing-overlap curve we use target timestamp followed by movie ID.

## Five counterexamples

Every low-overlap pair below has cosine 1 on just two movies. The table summarizes
T2_counterexample_ratings.csv and T4_low_vs_high_overlap_comparison.csv. Each high-overlap
neighbor maximizes the overlap for that target.

| Target | Low neighbor | Jaccard | High neighbor | Shared | Cosine | Jaccard | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| 5046 | 2045 | 0.00284 | 4169 | 457 | 0.9491 | 0.2173 | One star separates the users on both movies despite perfect cosine. |
| 1926 | 592 | 0.00408 | 4169 | 326 | 0.9671 | 0.1615 | Two shared favorites give little evidence about less liked movies. |
| 3967 | 254 | 0.00519 | 4169 | 237 | 0.9353 | 0.1186 | Even exact agreement at two different rating levels covers little of either history. |
| 4502 | 432 | 0.00637 | 4169 | 199 | 0.9722 | 0.1032 | The vectors are proportional although both scores differ by one star. |
| 929 | 826 | 0.00656 | 1181 | 205 | 0.9302 | 0.1568 | A three-star gap on both movies is invisible to cosine. |

## Analytical questions

**Q1.4.** Yes. For users 5046 and 2045 the common vectors are (4,4) and (5,5).
Their dot product is 40 and the product of their lengths is √32 × √50 = 40.
Cosine is 1 while Jaccard is 2/(688 + 19 − 2) = 0.00284. The T6 plot shows how
little the two measures move together. Pearson correlation is −0.0080 and only 0.46%
of pairs in the highest cosine decile also reach the Jaccard top decile.

**Q1.5.** Thirty shared ratings usually support a more stable estimate than three, but they
can document disagreement. With β = 20, a score of 0.90 on three ratings becomes 0.135,
while 0.10 on thirty stays 0.10. The first candidate still ranks higher if both rated the
requested movie. Check centering, sign and usable evidence before deciding. T7 also
shows that users can agree closely on the few films they have in common.

**Q1.6.** No. Keeping users 5046 and 4169 fixed, cosine falls from 0.97725 on three
movies to 0.97510 on four, then rises to 0.98240 on five. The Q16 curve changes in
both directions because each new rating pair changes the numerator and both norms.
In T5 the median falls from 0.9733 for 2–5 movies to 0.9439 above 100. The scatter
shows substantial variation within bins. Different pairs contribute to each bin, so
the trend alone does not establish what happens when a given pair adds a movie.

The training matrix is sparse and positive scores often align over tiny intersections.
Section 2 therefore tests centering and significance weighting separately, measuring
prediction error and coverage alongside changes in the neighbor lists.
