"""AIE425 Group 14 | Track D | Section 3 Part 4
Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

Checks for the final comparison. Run after run_section3_part4.py.
"""
import unittest

import numpy as np
import pandas as pd

from run_section3_part4 import OUT, KEY, compare, indexed, read_config, recommend, report


class DecisionTests(unittest.TestCase):
    def test_distinct_prediction_subsets(self):
        y = pd.Series([1., 2., 4.])
        pred = pd.DataFrame({"a": [1., np.nan, 4.], "b": [np.nan, 2., 3.]})
        scores, mask = compare(y, pred)
        self.assertEqual(mask.tolist(), [False, False, True])
        self.assertEqual(scores.loc["b", "mae"], .5)
        self.assertEqual(scores.loc["b", "common_mae"], 1.)
        with self.assertRaises(ValueError):
            compare(y, pred.assign(b=[np.nan, 2., np.nan]))

    def test_outside_ties(self):
        from ubcf import outside_top_r
        scores = np.array([np.nan, .99, .8, .8, .8, .9, 0., -.1, np.nan])
        counts = np.array([0, 30, 4, 8, 8, 2, 99, 99, 99])
        labels = np.array([0, 0, 1, 1, 2, 1, 2, 2, 2])
        # Higher similarity, then more overlap, then smaller user index.
        np.testing.assert_array_equal(outside_top_r(scores, counts, labels, 0, 2), [5, 3])
        np.testing.assert_array_equal(outside_top_r(scores, counts, labels, 0, 9), [5, 3, 4, 2])

    def test_priority(self):
        table = pd.DataFrame(dict(n_predicted=[9, 10, 10], common_rmse=[.1, .3, .4],
                                  common_mae=[.1, .2, .2], comparisons=[1, 5, 3]))
        self.assertEqual(recommend(table), 1)
        table.loc[2, "common_rmse"] = .3
        self.assertEqual(recommend(table), 2)

    def test_report_follows_alternate_winner(self):
        table = pd.read_csv(OUT / "R9_final_comparison.csv", index_col="variant")
        cfg = read_config(OUT.parent / "section3_part2/run_config.json")
        cfg.update(n_targets=30, requested_items=810)
        table.loc["item", "n_predicted"] = table.loc["global", "n_predicted"]
        table.loc["item", "common_rmse"] = 0.1
        self.assertIn("Recommend global item CF with adjusted cosine", report(table, cfg))

    def test_saved_results(self):
        table = pd.read_csv(OUT / "R9_final_comparison.csv", index_col="variant")
        pairs = indexed(pd.read_csv(OUT / "R9_aligned_predictions.csv"), KEY)
        self.assertTrue({"global", "item", "strict", "relaxed_R20"}.issubset(table.index))
        shared = pairs[table.index].notna().all(axis=1)
        np.testing.assert_array_equal(shared, pairs.common)
        for name, row in table.iterrows():
            errors = pairs[name] - pairs.actual
            self.assertEqual(row.n_predicted, errors.count())
            self.assertAlmostEqual(row.coverage_pct, 100*errors.count()/len(errors))
            self.assertAlmostEqual(row.rmse, np.sqrt((errors**2).mean()))
            self.assertAlmostEqual(row.common_rmse, np.sqrt((errors[shared]**2).mean()))
            self.assertAlmostEqual(row.online_s, row.similarity_s + row.prediction_s)
        decision = read_config(OUT / "R10_recommendation.json")
        self.assertEqual(decision["recommended"], recommend(table))


if __name__ == "__main__":
    unittest.main()
