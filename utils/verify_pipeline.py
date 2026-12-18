"""AIE425 Group 14 | Track D | Integrated result checks
Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)
Run after Sections 1-3 with the original MovieLens 1M split.
"""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "processed"
OUT = ROOT / "results"
sys.path.insert(0, str(ROOT / "section1_statistical_analysis"))
from part2_corating_similarity import pick_high_overlap_same_targets, growing_overlap_curve

KEY = ["user_id", "item_id"]


def read(part, file):
    return pd.read_csv(OUT / part / (file + ".csv"))


class PipelineTests(unittest.TestCase):
    def test_split(self):
        def ratings(name):
            rows = pd.read_csv(DATA / (name + ".csv")).set_index(KEY)
            self.assertTrue(rows.index.is_unique)
            return rows
        fit, val, full, test = map(ratings, ["train_fit", "val", "train_full", "test"])
        for train, held in [(fit, val), (full, test)]:
            self.assertTrue(train.index.intersection(held.index).empty)
            for field in KEY:
                self.assertTrue(held.index.get_level_values(field).isin(train.index.get_level_values(field)).all())
        pd.testing.assert_frame_equal(pd.concat([fit, val]).sort_index(), full.sort_index())
        self.assertEqual(len(full) + len(test), 1000209)
        targets = pd.read_csv(DATA / "target_users.csv")
        self.assertEqual(targets.activity.value_counts().to_dict(), dict(low=10, medium=10, high=10))
        for data, minimum in [(full, 20), (test, 10)]:
            self.assertTrue((data.groupby(level=0).size().loc[targets.user_id] >= minimum).all())

    def test_example_order(self):
        pairs = read("section1_part2", "T1_all_target_pairs")
        qualifying = (pairs.n_common >= 5) & (pairs.mad_common <= 0.5) & (pairs.jaccard <= 0.05)
        self.assertEqual(qualifying.sum(), read("section1_part2", "T7_count").value.item())
        selected = read("section1_part2", "T3_high_overlap_same_targets")
        self.assertEqual(selected.target_user.nunique(), 5)
        self.assertTrue((selected.n_common >= 50).all())
        repeated = pick_high_overlap_same_targets(pairs.iloc[::-1], selected.target_user)
        pd.testing.assert_frame_equal(selected, repeated.reset_index(drop=True))
        train = pd.read_csv(DATA / "train_full.csv")
        row = selected.iloc[0]
        curve = growing_overlap_curve(train.iloc[::-1], row.target_user, row.neighbor)
        pd.testing.assert_frame_equal(curve, read("section1_part2", "Q16_growing_overlap_curve"))

    def test_sweeps(self):
        neighbors = read("section2_part1", "cs2_discounted_top10")
        self.assertEqual(len(neighbors), 30*3*4*10)
        np.testing.assert_allclose(neighbors.weight, neighbors.similarity *
                                   np.minimum(neighbors.n_common, neighbors.beta)/neighbors.beta)
        for prefix, sweep in [("cs2", "beta"), ("cs3", "k")]:
            keys = ["setting", "method", "beta", "k"]
            if prefix == "cs2":
                keys.append("mode")
            scores = read("section2_part1", prefix + "_" + sweep + "_sweep").set_index(keys)
            predictions = read("section2_part1", prefix + "_predictions")
            groups = predictions.groupby(keys)
            self.assertEqual(len(groups), len(scores))
            for key, frame in groups:
                row = scores.loc[key]
                self.assertFalse(frame.duplicated(KEY).any())
                self.assertEqual(len(frame), row.n_requested)
                err = frame.pred_clipped - frame.rating
                self.assertEqual(err.count(), row.n_predicted)
                self.assertAlmostEqual(err.abs().mean(), row.mae)
                self.assertAlmostEqual(np.sqrt((err**2).mean()), row.rmse)

    def test_clusters(self):
        train = pd.read_csv(DATA / "train_full.csv")
        g = train.groupby("user_id").rating
        x = np.column_stack([g.mean(), np.log1p(g.size()), g.std(ddof=0)])
        x = (x-x.mean(axis=0))/x.std(axis=0)
        labels = read("section3_part1", "handoff_cluster_assignments_all_K").set_index("user_id")
        theory = read("section3_part3", "T1_4_7_8_comparisons_memory_imbalance").set_index("K")
        for row in read("section3_part1", "cs31_kmeans_metrics").itertuples():
            ids = labels.loc[g.size().index, f"cluster_K{row.K}"].to_numpy()
            centers = np.array([x[ids == i].mean(axis=0) for i in range(row.K)])
            distances = ((x[:,None,:]-centers)**2).sum(axis=2)
            np.testing.assert_array_equal(ids, distances.argmin(axis=1))
            self.assertAlmostEqual(distances.min(axis=1).sum(), row.wcss)
            sizes = np.bincount(ids).astype(np.int64)
            self.assertEqual(theory.loc[row.K,"C_cluster"], (sizes*(sizes-1)//2).sum())
            self.assertAlmostEqual(theory.loc[row.K,"mem_cluster_dense_MiB"], 8*(sizes**2).sum()/2**20)

    def test_preservation(self):
        users = read("section3_part2", "M3_M4_per_user_np10_and_errors").set_index("user_id")
        neighbors = read("section3_part2", "M1_M2_global_top10_with_clusters")
        self.assertFalse(neighbors.duplicated(["target_user", "neighbor"]).any())
        self.assertTrue((neighbors.groupby("target_user").size() == 10).all())
        same = neighbors.target_cluster == neighbors.neighbor_cluster
        np.testing.assert_allclose(same.groupby(neighbors.target_user).mean().loc[users.index],
                                   users.np10)
        evidence = read("section3_part1", "cs31_evidence_same_cluster_similarity").set_index("user_id")
        np.testing.assert_allclose(evidence.loc[users.index, "pct_global_top40_in_same_cluster"],
                                   100 * users.np40)

    def test_matched_errors(self):
        ev = read("section3_part2", "M6_test_predictions_all_variants")
        users = read("section3_part2", "M3_M4_per_user_np10_and_errors").set_index("user_id")
        cols = [col for col in ev if col.startswith("pred_")]
        matched = ev.dropna(subset=cols)
        for col in cols:
            err = (matched[col].clip(1, 5) - matched.rating).abs()
            np.testing.assert_allclose(users["matched_mae_" + col[5:]],
                                       err.groupby(matched.user_id).mean().loc[users.index])
        x, y = users.np10, users.matched_delta
        stats = read("section3_part2", "M7_np10_vs_error")
        self.assertTrue((stats.n_common == len(matched)).all())
        for a, b, value in [(x,y,stats.value.iloc[0]), (x.rank(),y.rank(),stats.value.iloc[1])]:
            self.assertAlmostEqual(((a-a.mean())*(b-b.mean())).mean() /
                                   (a.std(ddof=0)*b.std(ddof=0)), value)

    def test_confidence(self):
        evidence = read("section3_part4", "confidence_record")
        table = read("section3_part4", "R9_final_comparison").set_index("variant")
        self.assertFalse(evidence.duplicated(KEY + ["variant"]).any())
        self.assertEqual(set(evidence.variant), set(table.index))
        for name, rows in evidence.groupby("variant"):
            row = table.loc[name]
            self.assertEqual(len(rows), row.n_requested)
            self.assertEqual(rows.predicted.sum(), row.n_predicted)
            self.assertAlmostEqual(rows.absolute_error.mean(), row.mae)
            np.testing.assert_array_equal(rows.predicted, rows.neighbors_used > 0)
            np.testing.assert_allclose(rows.neighborhood_fill, rows.neighbors_used/rows.k)
            self.assertTrue(rows.neighborhood_fill.between(0,1).all())

    def test_artifacts(self):
        for path in OUT.glob("*/*.json"):
            json.loads(path.read_text(encoding="utf-8"))
        for path in OUT.glob("*/*.csv"):
            self.assertGreater(len(pd.read_csv(path)), 0, path)
        images = list(OUT.glob("*/*.png"))
        self.assertEqual(len(images), 23)
        for path in images:
            with Image.open(path) as image:
                image.verify()


if __name__ == "__main__":
    unittest.main(verbosity=2)
