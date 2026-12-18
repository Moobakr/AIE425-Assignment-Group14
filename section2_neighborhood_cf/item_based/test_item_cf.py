"""AIE425 Group 14 | Track D | Section 2 Part 2
Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)

Run directly after run_section2_part2.py.
"""
import unittest

import numpy as np
import pandas as pd

from item_cf import adjusted_cosine, predict, ubcf
from run_section2_part2 import OUT


class ItemTests(unittest.TestCase):
    def test_against_direct_calculation(self):
        # Includes an observed centered zero, singleton overlap, zero norm and disjoint items.
        ratings = np.array([[5, 4, 1, 0, 0, 0], [2, 1, 3, 0, 0, 0],
                            [0, 5, 1, 3, 4, 2], [0, 2, 4, 3, 0, 0]])
        u, i = np.nonzero(ratings)
        rm = ubcf.RatingMatrix(pd.DataFrame(dict(user_id=u, item_id=i, rating=ratings[u,i])))
        centered = np.where(ratings, ratings, np.nan)
        centered -= np.nanmean(centered, axis=1, keepdims=True)
        for i in range(6):
            sim, n = adjusted_cosine(rm, i)
            for j in range(6):
                common = (ratings[:,i] > 0) & (ratings[:,j] > 0)
                self.assertEqual(n[j], sum(common))
                x, y = centered[common,i], centered[common,j]
                den = np.linalg.norm(x)*np.linalg.norm(y)
                if i == j or n[j] < 2 or den == 0:
                    self.assertTrue(np.isnan(sim[j]))
                else:
                    self.assertAlmostEqual(sim[j], np.dot(x,y)/den)

    def test_rank_then_filter(self):
        rm = ubcf.RatingMatrix(pd.DataFrame(dict(user_id=[1,1,2], item_id=[1,3,2], rating=[1,5,3])))
        ids, weights, _ = ubcf.top_global(np.array([.25,1.,.75]), np.ones(3), 3)
        self.assertTrue(np.isnan(predict(rm, 0, ids[:1], weights[:1])[0]))
        self.assertEqual(predict(rm, 0, ids, weights)[0], 4.)

    def test_handoff(self):
        item = pd.read_csv(OUT / "handoff_best_item_based_predictions_test.csv")
        user = pd.read_csv(ubcf.RESULTS / "handoff_best_user_based_predictions_test.csv")
        keys = ["user_id", "item_id", "actual"]
        pd.testing.assert_frame_equal(item[keys], user[keys], check_dtype=False)
        self.assertTrue((item.pred_raw.isna() == (item.n_neighbors_used == 0)).all())
        evidence = pd.read_csv(OUT / "prediction_evidence.csv")
        totals = evidence.groupby(keys[:2]).contribution.sum()
        paired = pd.read_csv(OUT / "paired_predictions.csv").set_index(keys[:2])
        np.testing.assert_allclose((paired.user_mean + totals.reindex(paired.index)).to_numpy(),
                                   item.pred_raw, atol=1e-12, rtol=0)
        summary = pd.read_csv(OUT / "best_comparison.csv")
        mask = item.pred_clipped.notna() & user.pred_clipped.notna()
        for frame, row in zip([user,item], summary.itertuples()):
            err = frame.pred_clipped[mask] - frame.actual[mask]
            self.assertEqual(row.common_n, len(err))
            self.assertAlmostEqual(row.common_rmse, np.sqrt((err**2).mean()))
            self.assertAlmostEqual(row.common_mae, err.abs().mean())


if __name__ == "__main__":
    unittest.main()
