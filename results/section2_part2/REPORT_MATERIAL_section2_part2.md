# Section 2 Part 2 | Item-based collaborative filtering
Group 14 · Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

## Method and reproducibility

We reused the seed-425 split, 30 target users and Part 1 evaluation code. We fitted on train_fit for 972 validation requests and refitted on train_full for 1,239 test requests. The 20 examples are the ten least and ten most frequently rated of the 810 distinct requested test items, ordered by training count then ID. Counts range from 14–37 and 2,039–2,768. Only their identities enter this illustration. All requested items enter evaluation.

For each observed rating let x_ui = r_ui − mean_u, using the user's entire training history. For the common raters U of items i and j, Lecture 7 gives

    s_ij = sum_U(x_ui x_uj) / sqrt(sum_U(x_ui²) sum_U(x_uj²))
    w_ij = s_ij min(|U|, β) / β     or s_ij without discounting
    prediction_ui = mean_u + sum_Q(w_ij x_uj) / sum_Q(w_ij)

The Lecture 8 discount uses common users. We exclude self-pairs, fewer than two common ratings, denominators at or below 1e-12 and nonpositive scores from ranking. Ties favor larger overlap, then lower item ID. Following Lecture 7, Q contains only the items the user rated among the global top k. We do not refill the list. An empty intersection gives a missing prediction. We clip predictions to [1, 5] for scoring. With positive weights the result is a weighted average of observed user ratings.

## Case study 1 | How a high similarity can mislead

See target_items.csv, target_similarities.csv and target_top10.csv. Item 1455 has perfect adjusted cosine with item 1043 from just four common users. Across the 20 examples the unweighted top ten have a median of three common raters. The target user rarely rated these neighbors. Only 55 of 1,239 requests receive a prediction at k = 10.

For user 1926 and item 949, a single usable item produced 2.00 against an actual 4. The selected user model gave 4.54. With discounting and a larger neighborhood, 22 usable items gave 4.65. More evidence can still leave substantial disagreement. For user 2883 and item 1784, only item 2762 contributed despite 549 common raters. Its rating of 1 determined the prediction, while user CF gave 3.30 against an actual 3. For user 5016 and item 469, both usable neighbors had ratings of 5, producing 5 against an actual 2. User CF predicted 2.74. See baseline_disagreements.csv, largest_disagreements.csv and prediction_evidence.csv.

## Case study 2 | Significance weighting

We tested no discount and β in {5, 10, 20, 40} at k in {5, 10, 20, 40}. To prioritize availability we shortlisted models within one percentage point of maximum validation coverage, then minimized RMSE on shared shortlisted pairs, breaking ties by MAE and smaller k. Only β = 40, k = 40 qualified, with 94.03% validation coverage and RMSE 0.9623. The next highest coverage was 85.49%. This choice depends on the coverage objective.

![Error and coverage by threshold and list size](discount_effect.png)

The chart scores each predicted subset separately. At k = 10, β = 40 replaced 99.98% of the original neighbors on average across requested items. The median overlap across the 20 example lists rose to 26. Coverage rose from 4.44% to 69.90%. On the 47 shared requests RMSE fell from 1.1007 to 1.0048. At k = 40 coverage rose from 15.50% to 93.06% and RMSE on 188 shared requests fell from 1.2584 to 0.8706. The larger lists admit more usable ratings. Each sweep row compares against its own unweighted baseline at the same k.

Popularity groups split at the median training count of 434 across distinct requested items. At k = 40, β = 40, coverage increased from 9.38% to 92.47% for popular items and from 25.10% to 93.98% for less frequent items. Matched RMSE fell from 1.2261 to 0.8063 on 69 popular requests and from 1.2767 to 0.9057 on 119 less frequent requests. Popular items gained more by both measures here. At k = 10 popular-item RMSE increased on the nine shared requests, so this finding depends on k and limited overlap. See popularity_effect.csv.

## Section 2 recommendation

Choose **user-based mean-centered cosine, β = 20, k = 40**. It covered all requests and achieved MAE 0.6787 and RMSE 0.8734 on the 1,153 shared pairs. Adjusted cosine achieved 0.7013 and 0.9430 and missed 86 requests. See best_comparison.csv for both full and matched results. The item handoff preserves missing rows for later comparisons.

section2_comparison.csv includes all four methods at k = 10 and the selected configurations. Only 19 pairs are common to every row, so use the two-model comparison for the final decision. Top-ten replacement refers to global lists even at k = 40. The most extreme item error was four stars for user 3012 on item 2533.

Scoring 810 item queries required 3,001,050 directed candidate comparisons versus 181,170 for 30 user queries. The selected rows of section2_comparison.csv give the two stage times. Use the repeated R9 benchmark for the final runtime comparison. Similarity is cached once per method and repeated in the table for reference. These measurements exclude matrix construction and file I/O. The workload favors user CF. A persistent item cache could amortize costs over more users. The configuration file distinguishes the dense float64 estimate from actual cached score and count array bytes.

## Analytical questions

**Q2.9.** Subtracting each user's mean puts strict and generous raters on a common relative scale. A 4 can represent enthusiasm for one user and disappointment for another.

**Q2.10.** Yes. Items 571 and 457 have means 3.56 and 4.09 but adjusted cosine 0.9194 across ten common users. The angles depend on centered ratings within the overlap. Other raters also influence the two overall means.

**Q2.11.** Many common raters can stabilize an item relationship while a particular user has very few usable neighbors or atypical preferences. User 2883 illustrates both the strong overlap and the single contributing rating.

**Q2.12.** Lower MAE with lower coverage can reflect omission of difficult cases. Compare matched errors, successful counts and availability against the service's needs. A system that frequently abstains may require a fallback.
