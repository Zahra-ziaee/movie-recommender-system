"""Regression tests for online updates and cold/warm rating evaluation."""
import unittest

import numpy as np
import pandas as pd

from src.evaluation import OptimizedLightningEvaluator
from src.matrix_factorization import MatrixFactorizationSGD
from src.recommender import CompleteThesisRecommender


def tiny_data():
    return pd.DataFrame({
        "userId": [1, 1, 2, 2, 3, 3],
        "movieId": [10, 11, 10, 12, 11, 12],
        "rating": [4., 2., 5., 3., 1., 4.],
    })


def trained():
    cfg = {"n_factors": 3, "max_epochs": 1, "random_state": 7, "learning_rate": 0.03}
    return CompleteThesisRecommender(cfg).fit(tiny_data())


class TestIncremental(unittest.TestCase):
    def test_replace_rating_keeps_cardinality_and_matches_full_baseline(self):
        model = trained()
        n = model._rating_count
        before = model.baseline_predict(1, 10)
        model.add_rating_incremental(1, 10, 1.0)
        self.assertEqual(model._rating_count, n)
        self.assertEqual(model.user_ratings[1][10], 1.0)
        self.assertEqual(model.item_ratings[10][1], 1.0)
        self.assertNotAlmostEqual(before, model.baseline_predict(1, 10))
        expected = tiny_data()
        expected.loc[(expected.userId == 1) & (expected.movieId == 10), "rating"] = 1.0
        global_mean = expected.rating.mean()
        for u, i in [(1, 10), (2, 12), (3, 11)]:
            user_mean = expected[expected.userId == u].rating.mean()
            item_mean = expected[expected.movieId == i].rating.mean()
            self.assertAlmostEqual(model.baseline_predict(u, i), np.clip(user_mean + item_mean - global_mean, .5, 5))
        self.assertAlmostEqual(model.mf_model.global_mean, global_mean)

    def test_new_user_new_item_allocates_mf_vectors_and_recommendations(self):
        model = trained()
        n = model._rating_count
        model.add_rating_incremental(999, 888, 5.0)
        self.assertEqual(model._rating_count, n + 1)
        self.assertIn(999, model.mf_model.user_to_index)
        self.assertIn(888, model.mf_model.item_to_index)
        self.assertIn(999, model.user_ratings)
        self.assertIn(888, model.item_ratings)
        self.assertTrue(np.isfinite(model.predict_rating(999, 10)))
        self.assertTrue(np.isfinite(model.predict_rating(1, 888)))
        recs = model.recommend_items(999, n_items=3, candidate_items=[888, 10, 11, 12])
        self.assertNotIn(888, recs)
        self.assertTrue(set(recs).issubset({10, 11, 12}))

    def test_new_user_existing_item_and_existing_user_new_item(self):
        model = trained()
        model.add_rating_incremental(321, 10, 4.0)
        model.add_rating_incremental(1, 777, 2.0)
        self.assertIn(321, model.mf_model.user_to_index)
        self.assertIn(777, model.mf_model.item_to_index)
        self.assertTrue(np.isfinite(model.mf_model.predict(321, 777)))
        self.assertAlmostEqual(model.global_mean, (tiny_data().rating.sum() + 6) / 8)

    def test_idempotent_and_validated(self):
        model = trained()
        before = model.mf_model.user_factors.copy()
        model.add_rating_incremental(1, 10, 4.0)  # unchanged
        np.testing.assert_array_equal(model.mf_model.user_factors, before)
        self.assertEqual(model._rating_count, 6)
        for invalid in [float("nan"), float("inf"), -1.0, 5.5]:
            with self.assertRaises(ValueError):
                model.add_rating_incremental(1, 10, invalid)
        self.assertEqual(model.user_ratings[1][10], 4.0)

    def test_cache_invalidates_only_affected_pairs(self):
        model = trained()
        model.casm_engine.similarity_cache[(1, 2)] = 0.3
        model.casm_engine.similarity_cache[(2, 3)] = 0.2
        model.add_rating_incremental(1, 12, 2.0)
        self.assertNotIn((1, 2), model.casm_engine.similarity_cache)
        self.assertIn((2, 3), model.casm_engine.similarity_cache)

    def test_refit_discards_stale_users_and_mf_history(self):
        model = trained()
        model.add_rating_incremental(999, 999, 5.0)
        model.fit(tiny_data())
        self.assertNotIn(999, model.user_ratings)
        self.assertNotIn(999, model.mf_model.user_to_index)
        self.assertEqual(len(model.mf_model.training_history), 1)

    def test_reject_updates_before_fit_and_duplicate_fit(self):
        model = CompleteThesisRecommender({"max_epochs": 1})
        with self.assertRaises(RuntimeError):
            model.add_rating_incremental(1, 2, 3)
        duplicate = pd.concat([tiny_data(), tiny_data().iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            model.fit(duplicate)

    def test_mf_update_validates_steps_before_allocating(self):
        m = MatrixFactorizationSGD(n_factors=3, max_epochs=1)
        m.fit(tiny_data())
        with self.assertRaises(ValueError):
            m.update_single_interaction(999, 999, 4, n_steps=0)
        self.assertNotIn(999, m.user_to_index)

    def test_cold_start_metric_segments(self):
        model = trained()
        cases = pd.DataFrame({
            "userId": [1, 999, 1, 999],
            "movieId": [12, 10, 888, 888],
            "rating": [4.0, 5.0, 3.0, 2.0],
        })
        result = OptimizedLightningEvaluator().rating_evaluation(model, cases, sample_size=None)
        for name in ("warm", "cold_user_only", "cold_item_only", "both_cold"):
            self.assertEqual(result[f"{name}_count"], 1)
            self.assertTrue(np.isfinite(result[f"{name}_rmse"]))
        self.assertEqual(result["cold_user_interactions"], 2)
        self.assertEqual(result["cold_item_interactions"], 2)

    def test_empty_cold_segment_uses_none(self):
        model = trained()
        one_warm = pd.DataFrame({"userId": [1], "movieId": [12], "rating": [4.]})
        result = OptimizedLightningEvaluator().rating_evaluation(model, one_warm, sample_size=None)
        self.assertEqual(result["warm_count"], 1)
        self.assertIsNone(result["both_cold_rmse"])
        self.assertEqual(result["both_cold_count"], 0)


if __name__ == "__main__":
    unittest.main()
