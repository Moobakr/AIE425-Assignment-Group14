"""AIE425 Group 14 | Track D | Section 3 Part 4
Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

Reproduce the submitted models, validate their handoffs and generate R9/R10.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "section3_clustering_cf" / "complexity"))
sys.path.insert(0, str(ROOT / "section2_neighborhood_cf" / "item_based"))
import part3_complexity as cost
from item_cf import ItemModel
from metrics import evaluate

RESULTS = ROOT / "results"
OUT = RESULTS / "section3_part4"
ITEM = RESULTS / "section2_part2"
KEY = ["user_id", "item_id"]


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(frame, key):
    frame = frame.set_index(key)
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate keys for {key}")
    return frame


def align(path, requests):
    """Reject duplicate, missing, extra or relabeled requests before comparing."""
    frame = indexed(pd.read_csv(path).rename(columns={"rating": "actual"}), KEY)
    if len(frame) != len(requests) or not requests.index.isin(frame.index).all():
        raise ValueError(f"{path.name} does not match the fixed test requests")
    frame = frame.reindex(requests.index)
    np.testing.assert_array_equal(frame.actual, requests.actual, err_msg=path.name)
    return frame


def compare(actual, predictions):
    """The intersection includes every relaxed variant as well as both global models."""
    mask = predictions.notna().all(axis=1)
    if not mask.any():
        raise ValueError("No common predictions across methods")
    rows = []
    for name, pred in predictions.items():
        full = evaluate(actual, pred)
        matched = evaluate(actual[mask], pred[mask])
        rows.append(dict(variant=name, **full, common_n=int(mask.sum()),
                         common_mae=matched["mae"], common_rmse=matched["rmse"]))
    return pd.DataFrame(rows).set_index("variant"), mask


def recommend(table):
    """Service objective for this assignment, with no external latency or storage cap."""
    return table.sort_values(["n_predicted", "common_rmse", "common_mae", "comparisons"],
                             ascending=[False, True, True, True]).index[0]


def benchmark(st, cfg, item_cfg):
    """Use Part 3's stage timing convention. Candidate blocks are prepared offline."""
    labels = pd.read_csv(cost.S31 / "handoff_cluster_assignments_selectedK.csv")
    labels = indexed(labels, "user_id").loc[st.rm.user_ids, "cluster"].to_numpy()
    if len(np.unique(labels)) != cfg["K"]:
        raise ValueError("Cluster assignments disagree with selected K")
    targets = list(st.t_row.values())
    blocks = {c: cost.CandidateBlock(st.rm, np.flatnonzero(labels == c)) for c in np.unique(labels)}
    runs = {}

    def run(name, candidates):
        result = cost.online_run(st, candidates, cfg["beta"], cfg["k"])
        runs[name] = result
        return result["W"]

    global_scores = run("global", dict.fromkeys(targets))
    run("strict", {u: blocks[labels[u]] for u in targets})
    for r in cfg["R_values"]:
        candidates = {}
        for u in targets:
            outside = cost.outside_top_r(global_scores[u][0], labels, u, r)
            ids = np.concatenate([blocks[labels[u]].rows, outside])
            candidates[u] = cost.CandidateBlock(st.rm, ids)
        run(f"relaxed_R{r}", candidates)

    sim_times, pred_times = [], []
    for _ in range(cost.REPEATS):
        model = ItemModel(st)
        raw, _, _, _, elapsed = model.run(item_cfg["final_best_beta"], item_cfg["final_best_k"])
        sim_times.append(model.sim_seconds)
        pred_times.append(elapsed)
    runs["item"] = dict(raw=raw, sim_seconds=np.median(sim_times), pred_seconds=np.median(pred_times),
                        online_comparisons=len(model.cache)*(len(st.rm.item_ids)-1))
    return runs


def build_table(st, cfg, item_cfg, requests):
    previous = align(cost.S32 / "M6_test_predictions_all_variants.csv", requests)
    user = align(cost.S2 / "handoff_best_user_based_predictions_test.csv", requests)
    item = align(ITEM / "handoff_best_item_based_predictions_test.csv", requests)
    r8 = indexed(pd.read_csv(cost.OUT / "R8_final_complexity_comparison.csv"), "system")
    item_rows = pd.read_csv(ITEM / "section2_comparison.csv")
    item_row = item_rows[(item_rows.method == "adjusted_cosine") & item_rows.selected].iloc[0]
    K = cfg["K"]
    systems = {"global": "global user CF", "strict": f"strict clusters K={K}",
               **{f"relaxed_R{r}": f"relaxed K={K}, R={r}" for r in cfg["R_values"]},
               "item": "global item CF"}
    limitations = {
        "global": "All users searched per target. A dense table grows quadratically.",
        "strict": "Excludes useful users outside the cluster and can leave requests unanswered.",
        "item": "Global item lists can miss the user's history. Many distinct items require scoring.",
    }
    predictions = pd.DataFrame(index=requests.index)
    rows = []
    for name, result in benchmark(st, cfg, item_cfg).items():
        pred = np.clip(result["raw"], 1, 5)
        predictions[name] = pred
        if name == "item":
            reference = item_row
            expected = item.pred_clipped
            comparisons = reference.comparisons
            n = len(st.rm.item_ids)
            memory = n*n*8 / 1024**2
            pairs = cost.pairs(n)
            offline = np.nan
            beta, k = item_cfg["final_best_beta"], item_cfg["final_best_k"]
            np.testing.assert_equal(n*n*8, item_cfg["dense_float64_bytes"])
        else:
            reference = r8.loc[systems[name]]
            expected = previous["pred_" + name].clip(1, 5)
            comparisons = reference.online_comparisons_30_targets
            memory, pairs = reference.memory_MiB, reference.offline_unique_pairs
            offline = reference.offline_seconds
            beta, k = cfg["beta"], cfg["k"]
            if name == "global":
                np.testing.assert_allclose(pred, user.pred_clipped, atol=1e-12, rtol=0)
        np.testing.assert_allclose(pred, expected, atol=1e-12, rtol=0, err_msg=name)
        np.testing.assert_equal(int(comparisons), int(result["online_comparisons"]))
        stats = evaluate(st.ev_r, pred)
        for field in ("mae", "rmse", "coverage_pct"):
            np.testing.assert_allclose(stats[field], reference[field], atol=1e-10, rtol=0)
        rows.append(dict(variant=name, system=systems[name], beta=beta, k=k,
            comparisons=int(comparisons), similarity_s=result["sim_seconds"],
            prediction_s=result["pred_seconds"], online_s=result["sim_seconds"]+result["pred_seconds"],
            estimated_MiB=memory, offline_unique_pairs=int(pairs), prior_offline_s=offline,
            limitation=limitations.get(name, "Global outside-neighbor discovery adds offline work and storage.")))
    metrics, mask = compare(requests.actual, predictions)
    table = pd.DataFrame(rows).set_index("variant").join(metrics)
    return table, requests.join(predictions).assign(common=mask)

def report(table, cfg):
    winner = recommend(table)
    chosen = table.loc[winner]
    similarity = "adjusted cosine" if winner == "item" else "mean-centered cosine"
    g, s, i = (table.loc[key] for key in ("global", "strict", "item"))
    relaxed = table.loc[f"relaxed_R{max(cfg['R_values'])}"]
    short = ["# Section 3 Part 4 | Final engineering decision",
             "Group 14 · Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)",
             "",
             f"**Recommend {chosen.system} with {similarity}, β = {chosen.beta} and k = {chosen.k}.** "
             f"It answered {chosen.n_predicted:,} of {chosen.n_requested:,} requests. "
             f"On the {g.common_n:,} pairs every model predicted, its RMSE was {chosen.common_rmse:.4f}.",
             "",
             "We prioritize the number of answered requests, then shared-pair RMSE, MAE and finally "
             "online comparisons. This assumes the service can afford global search for this workload. "
             "No latency or memory limit was specified. The decision compares previously fitted configurations "
             "on the fixed test set. It is descriptive and needs fresh data for an independent deployment estimate.",
             "",
             "## R9 | Same requests, same machine",
             "",
             "| Model | Predicted | Coverage | MAE | RMSE | Shared MAE | Shared RMSE | Comparisons | Online ms | MiB | Principal limitation |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in table.itertuples():
        short.append(f"| {r.system} | {r.n_predicted:,} | {r.coverage_pct:.2f}% | {r.mae:.4f} | "
                     f"{r.rmse:.4f} | {r.common_mae:.4f} | {r.common_rmse:.4f} | {r.comparisons:,} | "
                     f"{1000*r.online_s:.1f} | {r.estimated_MiB:.2f} | {r.limitation} |")
    return "\n".join(short) + f"""

MAE and RMSE use each method's successful predictions. Shared columns use the intersection across all rows.
All user models use the Section 2 user settings. The item model uses adjusted cosine with β = {i.beta} and k = {i.k}.
K counts clusters and R limits additional users from outside the cluster.

## R10 | Is the cheapest approach the right choice?

For these requests, strict clustering examined {s.comparisons:,} candidates against {g.comparisons:,} globally,
a {100*(1-s.comparisons/g.comparisons):.2f}% reduction. It used {s.estimated_MiB:.2f} MiB of estimated
similarity storage against {g.estimated_MiB:.2f} MiB globally. Yet it missed {g.n_predicted-s.n_predicted}
requests and its shared RMSE was {s.common_rmse:.4f} versus {g.common_rmse:.4f}.
Those missed ratings matter when the service has no fallback.

{relaxed.system} answered {relaxed.n_predicted-s.n_predicted} more requests than strict clustering
for {relaxed.comparisons-s.comparisons:,} additional online comparisons. It still missed
{g.n_predicted-relaxed.n_predicted} requests. Its online cost assumes a ready list of outside neighbors.
Part 3 summed global and clustered stage medians, excluding outside-list extraction, to estimate {relaxed.prior_offline_s:.2f} s of offline work for this approach versus
{s.prior_offline_s:.2f} s for strict clustering. A service with a tight online budget and infrequent
refreshes could accept that trade-off.

Item CF missed {g.n_predicted-i.n_predicted} requests and had shared RMSE {i.common_rmse:.4f}.
The workload contains {cfg['n_targets']} target users and {cfg['requested_items']} distinct requested
items. Scoring so many item lists for relatively few users favors user CF. Reusing popular item lists
across a larger audience could change this ranking.

## Measurement and scope

Online time is the sum of the median similarity and prediction stage times over {cost.REPEATS} repeats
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
"""


def confidence_record(table, pairs):
    """Observable evidence for each prediction, without assuming calibrated probabilities."""
    previous = align(cost.S32 / "M6_test_predictions_all_variants.csv", pairs)
    item = align(ITEM / "handoff_best_item_based_predictions_test.csv", pairs)
    records = []
    for name, row in table.iterrows():
        used = item.n_neighbors_used if name == "item" else previous["used_" + name]
        available = pairs[name].notna()
        if not available.equals(used > 0) or not used.between(0, row.k).all():
            raise ValueError(f"Invalid evidence for {name}")
        records.append(pairs[["actual"]].assign(
            variant=name, beta=row.beta, k=row.k, prediction=pairs[name],
            predicted=available, neighbors_used=used, neighborhood_fill=used/row.k,
            absolute_error=(pairs.actual - pairs[name]).abs()))
    return pd.concat(records)


def main():
    cfg = read_config(cost.S32 / "run_config.json")
    user_cfg = read_config(cost.S2 / "best_config.json")
    item_cfg = read_config(ITEM / "best_config.json")
    selected = read_config(cost.S31 / "cs31_selected_k.json")
    if (cfg["K"] != selected["k_selected"] or cfg["method"] != "mcs" or
            any(cfg[key] != user_cfg["final_best_" + key] for key in ("method", "k", "beta"))):
        raise ValueError("Section 2 and Section 3 configurations disagree")
    data = cost.load_data()
    st = cost.Setting("final", data["train_full"], data["test"], data["target_users"].user_id)
    requests = indexed(st.ev[KEY + ["rating"]].rename(columns={"rating": "actual"}), KEY)
    table, pairs = build_table(st, cfg, item_cfg, requests)
    cfg.update(n_targets=len(st.target_ids), requested_items=len(np.unique(st.ev_i)))
    text = report(table, cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    confidence_record(table, pairs).to_csv(OUT / "confidence_record.csv")
    table.to_csv(OUT / "R9_final_comparison.csv")
    pairs.to_csv(OUT / "R9_aligned_predictions.csv")
    winner = recommend(table)
    chosen = table.loc[winner]
    decision = dict(recommended=winner, system=chosen.system,
                    method="adjusted_cosine" if winner == "item" else cfg["method"],
                    beta=int(chosen.beta), k=int(chosen.k),
                    priority=["max n_predicted", "min common_rmse", "min common_mae", "min comparisons"])
    (OUT / "R10_recommendation.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    (OUT / "REPORT_MATERIAL_section3_part4.md").write_text(text, encoding="utf-8")
    print(table[["n_predicted", "common_n", "common_rmse", "online_s"]])
    print("Recommended:", decision["recommended"])


if __name__ == "__main__":
    main()
