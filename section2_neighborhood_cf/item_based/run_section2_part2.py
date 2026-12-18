"""AIE425 Group 14 | Track D | Section 2 Part 2
Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

Run both case studies and build the Section 2 comparison from the fixed split.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from item_cf import ItemModel, ubcf

OUT = ubcf.RESULTS.parent / "section2_part2"
BETAS = [None, *ubcf.BETAS]
ITEM = "adjusted_cosine"


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)


def label(beta):
    return "none" if beta is None else str(beta)


def metrics(actual, pred, mask):
    common = ubcf.evaluate(actual[mask], pred[mask])
    return {**ubcf.evaluate(actual, pred), "common_n": common["n_predicted"],
            "common_mae": common["mae"], "common_rmse": common["rmse"]}


def sweep(model, split):
    """Fit once per split. Compare configurations on their shared predictions."""
    s = model.setting
    base = model.rank(None, 10)
    rows, predictions, changes = [], {}, []
    pairs = s.ev[["user_id", "item_id", "rating"]].copy()
    for beta in BETAS:
        for k in ubcf.KS:
            raw, used, ranked, _, elapsed = model.run(beta, k)
            pred = np.clip(raw, 1, 5)
            predictions[beta, k] = pred
            pairs[f"pred_beta_{label(beta)}_k_{k}"] = pred
            rows.append(dict(setting=split, method=ITEM, beta=label(beta), k=k,
                             mean_neighbors_used=used.mean(), similarity_seconds=model.sim_seconds,
                             prediction_seconds=elapsed))
            if k == 10:
                for i, (ids, _, _) in ranked.items():
                    before = base[i][0]
                    kept = len(set(before).intersection(ids))
                    changes.append(dict(item_id=s.rm.item_ids[i], beta=label(beta),
                                        before=len(before), after=len(ids), preserved=kept,
                                        pct_replaced=100*(1-kept/len(before)) if len(before) else np.nan))
    for row, ((beta, k), pred) in zip(rows, predictions.items()):
        baseline = predictions[None, k]
        mask = np.isfinite(pred) & np.isfinite(baseline)
        before = ubcf.evaluate(s.ev_r[mask], baseline[mask])
        row.update(baseline_common_rmse=before["rmse"], baseline_common_mae=before["mae"])
        row.update(metrics(s.ev_r, pred, mask))
    save(split + "_predictions", pairs)
    save(split + "_sweep", rows)
    return pd.DataFrame(rows), predictions, pd.DataFrame(changes)


def select(val, predictions, actual):
    """Prefer coverage within one percentage point of the maximum, then common RMSE."""
    keys = [key for key, keep in zip(predictions, val.coverage_pct >= val.coverage_pct.max()-1) if keep]
    mask = np.isfinite([predictions[key] for key in keys]).all(axis=0)
    if not mask.any():
        raise ValueError("No shared validation predictions for configuration selection")
    def loss(key):
        scores = ubcf.evaluate(actual[mask], predictions[key][mask])
        return scores["rmse"], scores["mae"], key[1]
    return min(keys, key=loss)


def case_study(model, changes):
    rm = model.rm
    counts = np.diff(rm.R_csc.indptr)
    items = np.array(sorted(model.cache, key=lambda i: (counts[i], rm.item_ids[i])))
    # Show both tails of the requested items, independent of their hidden ratings.
    targets = np.r_[items[:10], items[-10:]]
    median = np.median(counts[items])
    group = np.where(counts > median, "popular", "infrequent")
    profile = pd.DataFrame(dict(item_id=rm.item_ids[items], train_count=counts[items],
                                popularity=group[items], example=np.isin(items, targets)))
    save("target_items", profile[profile.example])
    save("neighbor_changes", changes.merge(profile, on="item_id", validate="many_to_one"))
    all_scores, lists = [], []
    for i in targets:
        sim, n = model.cache[i]
        candidates = np.arange(len(sim)) != i
        all_scores.append(pd.DataFrame(dict(item_id=rm.item_ids[i],
            neighbor_id=rm.item_ids[candidates], common_raters=n[candidates],
            adjusted_cosine=sim[candidates])))
    for beta in BETAS:
        ranked = model.rank(beta, 10)
        for i in targets:
            ids, scores, n = ranked[i]
            for rank, (j, score, count) in enumerate(zip(ids, scores, n), 1):
                lists.append(dict(item_id=rm.item_ids[i], beta=label(beta), rank=rank,
                    neighbor_id=rm.item_ids[j], common_raters=count,
                    adjusted_cosine=model.cache[i][0][j], weight=score))
    scores = pd.concat(all_scores)
    means = pd.Series(np.asarray(rm.R.sum(axis=0)).ravel()/counts, index=rm.item_ids)
    scores["item_mean"] = scores.item_id.map(means)
    scores["neighbor_mean"] = scores.neighbor_id.map(means)
    save("target_similarities", scores)
    save("target_top10", lists)
    return counts, group, median


def popularity(s, groups, predictions):
    rows = []
    for group in ("infrequent", "popular"):
        ix = groups[s.ev_i] == group
        y = s.ev_r[ix]
        for k in ubcf.KS:
            baseline = predictions[None, k][ix]
            for beta in BETAS:
                pred = predictions[beta, k][ix]
                common = np.isfinite(pred) & np.isfinite(baseline)
                before = ubcf.evaluate(y[common], baseline[common])
                rows.append(dict(popularity=group, k=k, beta=label(beta),
                    **metrics(y, pred, common), baseline_common_mae=before["mae"],
                    baseline_common_rmse=before["rmse"]))
    save("popularity_effect", rows)


def comparison(model, predictions, beta, k, counts, groups):
    """Align by both IDs and check that the previous stage used identical actual ratings."""
    s = model.setting
    prior = pd.read_csv(ubcf.RESULTS / "handoff_best_user_based_predictions_test.csv")
    keys = ["user_id", "item_id"]
    joined = s.ev[keys + ["rating"]].merge(prior, on=keys, how="left", validate="one_to_one")
    if len(prior) != len(joined) or not np.array_equal(joined.rating, joined.actual):
        raise ValueError("Stale Part 1 handoff. Rerun Section 2 Part 1 on the shared split.")
    config = json.loads((ubcf.RESULTS / "best_config.json").read_text())
    method, b, size = (config["final_best_" + field] for field in ("method", "beta", "k"))
    user = joined.pred_clipped.to_numpy()
    raw, used, _, evidence, _ = model.run(beta, k)
    item = predictions[beta, k]
    common = np.isfinite(item) & np.isfinite(user)
    rows = []
    for name, threshold, limit, pred in [(method, b, size, user), (ITEM, beta, k, item)]:
        rows.append(dict(method=name, beta=label(threshold), k=limit, **metrics(s.ev_r, pred, common)))
    save("best_comparison", rows)
    joined = joined.rename(columns={"pred_clipped": "user_pred", "n_neighbors_used": "user_neighbors",
                                    "pred_raw": "user_raw"}).drop(columns="rating")
    joined["item_pred"] = item
    joined["item_neighbors"] = used
    joined["train_count"] = counts[s.ev_i]
    joined["popularity"] = groups[s.ev_i]
    joined["user_mean"] = s.rm.mean[s.ev_u]
    joined["user_error"] = abs(user-s.ev_r)
    joined["item_error"] = abs(item-s.ev_r)
    joined["gap"] = abs(item-user)
    joined["baseline_item_pred"] = predictions[None, 10]
    joined["baseline_neighbors"] = model.run(None, 10)[1]
    joined["baseline_gap"] = abs(user-predictions[None, 10])
    save("paired_predictions", joined)
    save("largest_disagreements", joined.nlargest(10, "gap"))
    save("baseline_disagreements", joined.nlargest(10, "baseline_gap"))
    details = []
    for u, i, (ids, weights, n) in zip(s.ev_u, s.ev_i, evidence):
        for j, weight, count in zip(ids, weights, n):
            details.append(dict(user_id=s.rm.user_ids[u], item_id=s.rm.item_ids[i],
                neighbor_id=s.rm.item_ids[j], rating=s.rm.R[u,j], common_raters=count,
                weight=weight, contribution=weight*(s.rm.R[u,j]-s.rm.mean[u])/weights.sum()))
    save("prediction_evidence", details)
    handoff = joined[keys + ["actual"]].assign(pred_raw=raw, pred_clipped=item,
        n_neighbors_used=used, method=ITEM, beta=label(beta), k=k)
    save("handoff_best_item_based_predictions_test", handoff)
    return method, b, size, user


def consolidate(model, test, predictions, changes, selected, prior):
    """Compare all four methods at k=10 plus both validation-selected models."""
    s = model.setting
    method, b, size, user = prior
    stability = pd.read_csv(ubcf.RESULTS / "cs2_neighbor_replacement_summary.csv")
    rows, preds = [], []
    for name in ubcf.METHODS + [ITEM]:
        configs = [(beta, 10) for beta in BETAS]
        best = selected if name == ITEM else (b, size) if name == method else None
        if best and best not in configs:
            configs.append(best)
        for beta, k in configs:
            if name == ITEM:
                pred = predictions[beta,k]
                timing = test[(test.beta == label(beta)) & (test.k == k)].iloc[0]
                sim, elapsed = model.sim_seconds, timing.prediction_seconds
                replaced = changes.loc[changes.beta == label(beta), "pct_replaced"].mean()
                comparisons = len(model.cache)*(len(s.rm.item_ids)-1)
            else:
                result = ubcf.run_config(s, name, beta, ks=[k])
                pred = np.clip(result["raw"][k], 1, 5)
                sim, elapsed = s.sim_seconds[name], result["pred_seconds"]
                replaced = 0 if beta is None else stability.loc[
                    (stability.method == name) & (stability.beta == beta), "mean_pct_replaced"].item()
                comparisons = len(s.target_ids)*(len(s.rm.user_ids)-1)
                if best == (beta, k):
                    np.testing.assert_allclose(pred, user, atol=1e-12, rtol=0)
            worst = np.nanargmax(abs(pred-s.ev_r))
            rows.append(dict(method=name, beta=label(beta), k=k, selected=best == (beta,k),
                mean_top10_pct_replaced=replaced, comparisons=comparisons, similarity_seconds=sim,
                prediction_seconds=elapsed, worst_user=s.ev.user_id.iloc[worst],
                worst_item=s.ev.item_id.iloc[worst], worst_actual=s.ev_r[worst], worst_pred=pred[worst],
                max_abs_error=abs(pred[worst]-s.ev_r[worst])))
            preds.append(pred)
    common = np.isfinite(preds).all(axis=0)
    for row, pred in zip(rows, preds):
        row.update(metrics(s.ev_r, pred, common))
    save("section2_comparison", rows)


def plot(test):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for k, data in test.groupby("k"):
        for ax, field, title in zip(axes, ["rmse", "coverage_pct"],
                                    ["RMSE on each predicted subset", "Coverage (%)"]):
            ax.plot(data.beta, data[field], marker="o", label=f"k = {k}")
            ax.set(xlabel="Discount threshold (β)", ylabel=title)
            ax.grid(axis="y", alpha=.25)
    axes[1].legend(ncol=2)
    fig.suptitle("Adjusted cosine on the 30 target users")
    fig.savefig(OUT / "discount_effect.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = ubcf.load_data()
    targets = data["target_users"].user_id
    validation = ItemModel(ubcf.Setting("val", data["train_fit"], data["val"], targets))
    val, val_preds, _ = sweep(validation, "val")
    beta, k = select(val, val_preds, validation.setting.ev_r)
    del validation
    model = ItemModel(ubcf.Setting("test", data["train_full"], data["test"], targets))
    test, predictions, changes = sweep(model, "test")
    counts, groups, median = case_study(model, changes)
    popularity(model.setting, groups, predictions)
    prior = comparison(model, predictions, beta, k, counts, groups)
    consolidate(model, test, predictions, changes, (beta,k), prior)
    config = dict(final_best_method=ITEM, final_best_beta=beta, final_best_k=k,
        criterion="Within 1 percentage point of maximum validation coverage, then lowest shared RMSE, MAE, k",
        popularity_median=float(median), requested_items=len(model.cache),
        dense_float64_bytes=8*len(counts)**2,
        cached_score_and_count_bytes=sum(x.nbytes+n.nbytes for x,n in model.cache.values()))
    (OUT / "best_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    plot(test)
    print(pd.read_csv(OUT / "best_comparison.csv").to_string(index=False))


if __name__ == "__main__":
    main()
