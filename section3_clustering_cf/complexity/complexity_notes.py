"""Track A · Mohamed Waleed (222101448) · AIE425 Group 14.
Refresh R8 interpretation from the most recent benchmark files.
"""
import json
from pathlib import Path

import pandas as pd


def main():
    out = Path(__file__).resolve().parents[2] / "results" / "section3_part3"
    summary = json.loads((out / "summary.json").read_text())
    cfg = summary["config"]
    k = cfg["K_selected"]
    info = summary["Q3_12_break_even"]
    theory = pd.read_csv(out / "T1_4_7_8_comparisons_memory_imbalance.csv")
    offline = pd.read_csv(out / "T5_6_10_offline_measured.csv").set_index("K")
    online = pd.read_csv(out / "T5_6_9_online_measured.csv")
    partitions = pd.read_csv(out / "Q3_11_same_K_different_partitions.csv")
    final = pd.read_csv(out / "R8_final_complexity_comparison.csv")
    strict = online[online.system == "strict"].set_index("K").sort_index()
    first, last = strict.iloc[0], strict.iloc[-1]
    selected = theory.set_index("K").loc[k]
    point = info["break_even_target_requests"]
    breakeven = (f"about {point:.1f} target-user requests" if point is not None
                 else "no finite break-even point because similarity time did not decrease")
    text = f"""# Section 3 Part 3 · Computational complexity
Track A · Mohamed Waleed (222101448) · Group 14

The benchmark uses {cfg['m_users']:,} training users and {cfg['n_test_pairs']:,} requests from
{cfg['n_targets']} targets. All models use mean-centered cosine, β={cfg['beta']} and k={cfg['k']}.
Stage times are medians of {cfg['repeats']} runs. Totals sum stage medians.

## Counts, storage and offline cost

Global unique pairs equal m(m−1)/2. Within clusters, sum m_c(m_c−1)/2 over clusters c.
Reduction is 100 × (1 − clustered/global) and the theoretical factor is global/clustered.
A dense float64 table uses 8m² bytes, or 8 times the sum of squared cluster sizes for blocks.
One MiB is 1,048,576 bytes. The measured global score array contains
{summary['global_dense_matrix_bytes_measured']:,} bytes. Temporary arrays consume extra memory.
The offline loops evaluate both directions of each unique pair.

| K | Unique pairs | Reduction | Dense MiB | K-means s | Scoring s | Total s | Pair factor | Scoring speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Global | {selected.C_global:,.0f} | 0% | {selected.mem_global_dense_MiB:.2f} | 0 | {offline.loc[0,'similarity_seconds']:.3f} | {offline.loc[0,'total_offline_seconds']:.3f} | 1 | 1 |
"""
    for t in theory.itertuples():
        o = offline.loc[t.K]
        text += (f"| {t.K} | {t.C_cluster:,} | {t.reduction_pct:.2f}% | {t.mem_cluster_dense_MiB:.2f} "
                 f"| {o.kmeans_seconds:.3f} | {o.similarity_seconds:.3f} | {o.total_offline_seconds:.3f} "
                 f"| {t.reduction_factor:.2f} | {o.measured_speedup_similarity:.2f} |\n")
    text += f"""
## Online cost and prediction quality

Online measurements score candidates on demand, select usable neighbors and aggregate their ratings.
Only the final weighted average scales directly with k. The search and sorting steps also depend
on eligible raters. MAE and coverage describe each model's predictions. Shared RMSE uses
the same {first.n_common_pairs:,.0f} requests across the entire K sweep.

| System | K | R | Comparisons | Scoring s | Prediction s | MAE | Coverage | Shared RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for r in online.itertuples():
        text += (f"| {r.system} | {r.K} | {r.R} | {r.online_comparisons:,} | {r.sim_seconds:.4f} "
                 f"| {r.pred_seconds:.4f} | {r.mae:.4f} | {r.coverage_pct:.2f}% | {r.rmse_common:.4f} |\n")
    text += f"""
## Analytical questions

**Q3.9.** F1 compares pair savings with measured time. At K={k}, online comparisons
fell {strict.loc[k,'comparison_reduction_pct']:.2f}% and total time fell
{strict.loc[k,'total_time_reduction_pct']:.2f}%. Extracting target rows and allocating vectors
cost time even for a tiny block (approximately {info['per_call_overhead_ms']:.3f} ms per call).
Sparse work also varies with ratings per candidate. K-means and constructing blocks add offline work.

**Q3.10.** Yes. In F2, moving from K={first.name} to K={last.name} reduces comparisons
from {first.online_comparisons:,} to {last.online_comparisons:,} while matched RMSE rises
from {first.rmse_common:.4f} to {last.rmse_common:.4f}. Coverage drops from
{first.coverage_pct:.2f}% to {last.coverage_pct:.2f}%. Smaller neighborhoods exclude
useful raters. Intermediate K values need not follow a monotonic trend.

**Q3.11.** Large clusters contribute quadratically. F3 shows the actual K={k} partition
requires {selected.C_cluster:,.0f} pairs versus {selected.C_cluster_if_balanced:,.0f} when
balanced, a factor of {selected.imbalance_ratio:.3f}. With the same K, two large clusters
plus singletons require {partitions.C_cluster.iloc[1]:,} comparisons and one giant cluster
plus singletons requires {partitions.C_cluster.iloc[2]:,}. A single large group can erase most savings.

**Q3.12.** At K={k}, setup takes {info['clustering_setup_seconds']:.3f} s. Dividing by
per-target similarity savings gives {breakeven}. Frequent refreshes, low demand,
unbalanced sizes or many restarts can consume those savings. Strict offline work totals
{offline.loc[k,'total_offline_seconds']:.3f} s. Our relaxed design adds global discovery
to the strict stages, giving an estimated {final.offline_seconds.iloc[-1]:.3f} s
versus {offline.loc[0,'total_offline_seconds']:.3f} s globally. The estimate excludes
outside-list extraction. It assumes both scoring passes. R8 counts distinct pairs once,
even if the two passes repeat some work. Relaxation adds one ID and score per outside
neighbor per user to persistent block storage. See R8_final_complexity_comparison.csv.
"""
    (out / "REPORT_MATERIAL_section3_part3.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
