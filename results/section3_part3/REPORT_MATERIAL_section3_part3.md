# Section 3 Part 3 · Computational complexity
Track A · Mohamed Waleed (222101448) · Group 14

The benchmark uses 6,040 training users and 1,239 requests from
30 targets. All models use mean-centered cosine, β=20 and k=40.
Stage times are medians of 3 runs. Totals sum stage medians.

## Counts, storage and offline cost

Global unique pairs equal m(m−1)/2. Within clusters, sum m_c(m_c−1)/2 over clusters c.
Reduction is 100 × (1 − clustered/global) and the theoretical factor is global/clustered.
A dense float64 table uses 8m² bytes, or 8 times the sum of squared cluster sizes for blocks.
One MiB is 1,048,576 bytes. The measured global score array contains
291,852,800 bytes. Temporary arrays consume extra memory.
The offline loops evaluate both directions of each unique pair.

| K | Unique pairs | Reduction | Dense MiB | K-means s | Scoring s | Total s | Pair factor | Scoring speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Global | 18,237,780 | 0% | 278.33 | 0 | 18.749 | 18.749 | 1 | 1 |
| 5 | 3,951,781 | 78.33% | 60.35 | 0.339 | 4.167 | 4.521 | 4.62 | 4.50 |
| 10 | 1,981,436 | 89.14% | 30.28 | 1.081 | 2.540 | 3.638 | 9.20 | 7.38 |
| 15 | 1,331,357 | 92.70% | 20.36 | 1.614 | 1.765 | 3.397 | 13.70 | 10.62 |
| 20 | 1,049,153 | 94.25% | 16.05 | 2.309 | 1.455 | 3.784 | 17.38 | 12.88 |
| 30 | 688,506 | 96.22% | 10.55 | 3.368 | 1.136 | 4.526 | 26.49 | 16.51 |
| 50 | 420,522 | 97.69% | 6.46 | 5.691 | 0.891 | 6.608 | 43.37 | 21.04 |

## Online cost and prediction quality

Online measurements score candidates on demand, select usable neighbors and aggregate their ratings.
Only the final weighted average scales directly with k. The search and sorting steps also depend
on eligible raters. MAE and coverage describe each model's predictions. Shared RMSE uses
the same 1,156 requests across the entire K sweep.

| System | K | R | Comparisons | Scoring s | Prediction s | MAE | Coverage | Shared RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 0 | 0 | 181,170 | 0.0902 | 0.0732 | 0.6912 | 100.00% | 0.8756 |
| strict | 5 | 0 | 39,359 | 0.0254 | 0.0406 | 0.6964 | 99.52% | 0.8772 |
| strict | 10 | 0 | 18,975 | 0.0135 | 0.0316 | 0.7071 | 98.87% | 0.8985 |
| strict | 15 | 0 | 12,657 | 0.0099 | 0.0283 | 0.7067 | 98.71% | 0.8883 |
| relaxed | 15 | 5 | 12,807 | 0.0104 | 0.0278 | 0.7122 | 99.27% | 0.8911 |
| relaxed | 15 | 10 | 12,957 | 0.0106 | 0.0286 | 0.7079 | 99.44% | 0.8906 |
| relaxed | 15 | 20 | 13,257 | 0.0111 | 0.0290 | 0.6989 | 99.76% | 0.8843 |
| strict | 20 | 0 | 10,150 | 0.0089 | 0.0273 | 0.7158 | 97.74% | 0.9085 |
| strict | 30 | 0 | 6,530 | 0.0065 | 0.0244 | 0.7163 | 96.37% | 0.9159 |
| strict | 50 | 0 | 3,926 | 0.0048 | 0.0226 | 0.7318 | 95.08% | 0.9367 |

## Analytical questions

**Q3.9.** F1 compares pair savings with measured time. At K=15, online comparisons
fell 93.01% and total time fell
76.63%. Extracting target rows and allocating vectors
cost time even for a tiny block (approximately 0.087 ms per call).
Sparse work also varies with ratings per candidate. K-means and constructing blocks add offline work.

**Q3.10.** Yes. In F2, moving from K=5 to K=50 reduces comparisons
from 39,359 to 3,926 while matched RMSE rises
from 0.8772 to 0.9367. Coverage drops from
99.52% to 95.08%. Smaller neighborhoods exclude
useful raters. Intermediate K values need not follow a monotonic trend.

**Q3.11.** Large clusters contribute quadratically. F3 shows the actual K=15 partition
requires 1,331,357 pairs versus 1,213,035 when
balanced, a factor of 1.098. With the same K, two large clusters
plus singletons require 9,078,211 comparisons and one giant cluster
plus singletons requires 18,153,325. A single large group can erase most savings.

**Q3.12.** At K=15, setup takes 1.632 s. Dividing by
per-target similarity savings gives about 609.4 target-user requests. Frequent refreshes, low demand,
unbalanced sizes or many restarts can consume those savings. Strict offline work totals
3.397 s. Our relaxed design adds global discovery
to the strict stages, giving an estimated 22.146 s
versus 18.749 s globally. The estimate excludes
outside-list extraction. It assumes both scoring passes. R8 counts distinct pairs once,
even if the two passes repeat some work. Relaxation adds one ID and score per outside
neighbor per user to persistent block storage. See R8_final_complexity_comparison.csv.
