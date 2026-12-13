# Report material - Section 3 Part 3: Computational Complexity Challenge
Track A - Mohamed Waleed (222101448) - Group 14
All numbers come from `section3_clustering_cf/complexity/part3_complexity.py` (files in this folder).
Setting (from Track C): mean-centred cosine, discount β = 20, k = 40, selected K = 15; relaxed R ∈ {5, 10, 20} (Track B).
m = 6,040 training users (all clustered). Online evaluation: 30 target users, 1,239 test ratings.
Comparison counts and memory are exact. **Timings are wall-clock medians of 3 runs on one machine and change
from run to run** (the global offline table took 14.0 s in one run and 12.0 s in the next); quote the CSV of
your final run.

## Formulas
C_global = m(m−1)/2 · C_cluster = Σ_c m_c(m_c−1)/2 · Reduction = (1 − C_cluster/C_global)·100 ·
Factor = C_global / C_cluster · Memory = stored values × 8 bytes (MB = 1024² bytes) ·
dense global = m² values, dense clusters = Σ m_c² values · balanced = sizes ⌊m/K⌋ or ⌈m/K⌉.

## T1–T4, T7, T8: comparison counts, memory, imbalance (`T1_4_7_8_comparisons_memory_imbalance.csv`)
| K | sizes (min–max) | C_cluster | Reduction | Factor | balanced C | actual/balanced | dense memory |
|---|---|---|---|---|---|---|---|
| global | – | 18,237,780 | – | 1 | – | – | 278.33 MB |
| 5 | 699–1,657 | 3,951,781 | 78.33% | 4.6 | 3,645,140 | ×1.084 | 60.35 MB |
| 10 | 348–886 | 1,981,436 | 89.14% | 9.2 | 1,821,060 | ×1.088 | 30.28 MB |
| **15** | 165–640 | **1,331,357** | **92.70%** | **13.7** | 1,213,035 | ×1.098 | **20.36 MB** |
| 20 | 60–518 | 1,049,153 | 94.25% | 17.4 | 909,020 | ×1.154 | 16.06 MB |
| 30 | 42–369 | 688,506 | 96.23% | 26.5 | 605,010 | ×1.138 | 10.55 MB |
| 50 | 2–225 | 420,522 | 97.69% | 43.4 | 361,800 | ×1.162 | 6.46 MB |
Storing only one triangle halves memory (global 139.14 MB, K = 15: 10.16 MB). The measured size of the dense
global NumPy array was 291,841,600 bytes = 278.33 MB, matching m²·8.

Imbalance (T8): K-means clusters are uneven (coefficient of variation of sizes 0.29–0.40), so every K needs
8–16% more comparisons than a balanced split (K = 15: +118,322 pairs). Because the cost of a cluster grows with
m_c², the largest clusters dominate the total.

## T5, T6, T10: measured OFFLINE stage - build every similarity table (`T5_6_10_offline_measured.csv`)
Each user's similarity row is computed with the shared `similarity_to_all` (global: against all users;
strict: against its own cluster only), discounted, and stored.
| K | K-means fit | similarity tables | total offline | theory factor | measured factor (similarity) | measured factor (total) |
|---|---|---|---|---|---|---|
| global | – | 11.98 s | 11.98 s | 1 | 1 | 1 |
| 5 | 0.22 s | 4.14 s | 4.37 s | 4.6 | 2.9 | 2.7 |
| 10 | 0.55 s | 2.41 s | 2.97 s | 9.2 | 5.0 | 4.0 |
| **15** | 0.84 s | 1.47 s | **2.33 s** | **13.7** | **8.1** | **5.1** |
| 20 | 1.09 s | 1.22 s | 2.32 s | 17.4 | 9.9 | 5.2 |
| 30 | 1.54 s | 0.96 s | 2.52 s | 26.5 | 12.5 | 4.8 |
| 50 | 2.83 s | 0.88 s | 3.74 s | 43.4 | 13.6 | 3.2 |
Fixed per-call overhead (a similarity call that scans only 2 candidates): ≈ 0.069 ms per call, ≈ 0.42 s for
the 6,040 calls - present in every configuration and not reduced by clustering. Within-cluster similarities
were checked to equal the same pairs in the global table (clustering changes who is compared, not the value).

## T5, T6, T9: measured ONLINE stage - 30 target users, 1,239 test pairs (`T5_6_9_online_measured.csv`)
| system | comparisons | similarity s | prediction s | time reduction | MAE | RMSE | coverage | RMSE (1,156 common pairs) |
|---|---|---|---|---|---|---|---|---|
| global | 181,170 | 0.094 | 0.070 | – | 0.6912 | 0.8912 | 100.00% | 0.8756 |
| strict K=5 | 39,359 (−78.3%) | 0.033 | 0.029 | −61.8% | 0.6964 | 0.9031 | 99.52% | 0.8772 |
| strict K=10 | 18,975 (−89.5%) | 0.019 | 0.020 | −75.9% | 0.7071 | 0.9221 | 98.87% | 0.8985 |
| **strict K=15** | 12,657 (−93.0%) | 0.015 | 0.017 | −81.0% | 0.7067 | 0.9161 | 98.71% | 0.8883 |
| relaxed K=15, R=5 | 12,807 | 0.018 | 0.017 | −78.5% | 0.7122 | 0.9211 | 99.27% | 0.8911 |
| relaxed K=15, R=10 | 12,957 | 0.019 | 0.017 | −77.8% | 0.7079 | 0.9172 | 99.44% | 0.8906 |
| relaxed K=15, R=20 | 13,257 | 0.019 | 0.017 | −78.0% | 0.6989 | 0.9049 | 99.76% | 0.8843 |
| strict K=20 | 10,150 (−94.4%) | 0.013 | 0.016 | −82.3% | 0.7158 | 0.9195 | 97.74% | 0.9085 |
| strict K=30 | 6,530 (−96.4%) | 0.010 | 0.013 | −86.0% | 0.7163 | 0.9299 | 96.37% | 0.9159 |
| strict K=50 | 3,926 (−97.8%) | 0.007 | 0.012 | −88.3% | 0.7318 | 0.9471 | 95.08% | 0.9367 |
Consistency: strict predictions for every K and the global predictions are identical to Track C's hand-off file;
relaxed MAE values are identical to Track B's M9 table (summary.json, `consistency_checks`).

## T10: offline vs online cost
| | Offline (once, then refreshed periodically) | Online (per request) |
|---|---|---|
| global | all-pairs table: O(m² · n′) time, m² stored values (278 MB) | look up neighbours / predict: O(k) per prediction |
| strict | K-means O(K·m·d·iterations·restarts) + blocks + Σ m_c² · n′ time, Σ m_c² stored (20 MB at K = 15) | same O(k) lookup, or |C(u)| similarity computations if computed on request |
| relaxed | strict + each user's similarity to ALL users to find its R best outsiders (≈ global table cost) + R extra values per user | |C(u)| + R computations |
Measured: offline global 11.98 s vs 2.33 s at K = 15; relaxed offline ≈ 2.33 + 11.98 = 14.31 s (more than global),
because finding the outsiders needs every global similarity.

## Final comparison handed to Part 4 (`R8_final_complexity_comparison.csv`)
| system | MAE | RMSE | coverage | offline pairs | online comparisons | offline s | memory |
|---|---|---|---|---|---|---|---|
| global user CF | 0.6912 | 0.8912 | 100.00% | 18,237,780 | 181,170 | 11.98 | 278.33 MB |
| strict K = 15 | 0.7067 | 0.9161 | 98.71% | 1,331,357 | 12,657 | 2.33 | 20.36 MB |
| relaxed K = 15, R = 20 | 0.6989 | 0.9049 | 99.76% | 18,237,780 | 13,257 | 14.31 | 22.20 MB |

## Analytical questions
**Q3.9 - Why does a 90% cut in comparisons give a smaller cut in execution time?**
Because comparisons are only part of the work. (1) Every similarity call has fixed work - extracting the target's
row, building its vectors - measured at ≈ 0.07 ms per call (≈ 0.42 s for 6,040 users), which clustering cannot
remove: at K = 15 it is about 28% of the 1.47 s similarity stage. (2) Clustering adds its own offline work:
K-means (0.84 s at K = 15, 2.83 s at K = 50) and building the cluster blocks. (3) The prediction stage does not
scale with the candidate count: online it stayed between 0.012 and 0.070 s. (4) Sparse-matrix cost depends on the
number of stored ratings in the candidate rows, not just their count, and heavy raters are not spread evenly.
Evidence: at K = 50 comparisons fall by 97.7% (factor 43.4) but the offline similarity time falls by only 92.6%
(factor 13.6) and the total offline time by 68.8% (factor 3.2); online, a 93.0% cut in comparisons at K = 15
gives an 81.0% cut in total time.

**Q3.10 - Can more clusters reduce cost while increasing error?**
Yes. From K = 5 to K = 50 online comparisons fall from 39,359 to 3,926, while RMSE on the same 1,156 pairs rises
from 0.877 to 0.937 (global 0.876) and coverage drops from 99.52% to 95.08%. Smaller clusters remove good
neighbours (Track B, Q38_np10_by_K.csv: average NP@10 falls from 23.7% at K = 5 to 3.3% at K = 50) and leave some test items with
no rater inside the cluster. The trend is not perfectly smooth (K = 15 has lower RMSE than K = 10), because which
neighbours are lost depends on where the boundaries fall.

**Q3.11 - Why can two configurations with the same K need very different numbers of comparisons?**
Because the cost is Σ m_c(m_c−1)/2, which grows with the square of each cluster size: one large cluster costs
far more than several small ones with the same total. For K = 15 (`Q3_11_same_K_different_partitions.csv`):
balanced sizes 1,213,035 pairs (−93.35%); two large clusters + 13 singletons 9,078,211 (−50.22%); one giant
cluster + 14 singletons 18,153,325 (−0.46%, almost no saving). The real K-means result sits in between:
1,331,357 pairs, ×1.098 the balanced count. Different seeds, features or K-means restarts give different size
patterns and therefore different costs.

**Q3.12 - When can clustering cost more than it saves?**
(1) When K-means is expensive relative to the similarity it saves: at K = 50 the total offline time (3.74 s) is
higher than at K = 15 (2.33 s) because K-means alone takes 2.83 s. (2) When there are few requests: computing
similarities on request saves ≈ 2.6 ms per target at K = 15, so the 0.86 s of clustering set-up pays off only
after ≈ 326 target-user requests. (3) When the data changes quickly and the clusters must be recomputed often.
(4) When m is small - the global table is already cheap. (5) When the fix for missing neighbours needs global
similarities anyway: the relaxed variant must compute every user's similarity to all users to find its R best
outsiders, so its offline cost (≈ 14.3 s) exceeds plain global CF (≈ 12.0 s). (6) When clusters are very uneven
(Q3.11), so the saving almost disappears.
