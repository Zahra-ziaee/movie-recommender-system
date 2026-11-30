"""Deterministic small-data checks: no large MovieLens training required."""
import unittest

import pandas as pd

from src.data_loader import split_ratings
from src.evaluation import (
    OptimizedLightningEvaluator,
    f1_at_k,
    mae,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    rmse,
)


class FakeRecommender:
    def __init__(self):
        self.user_ratings = {1: {10: 3.0}, 2: {11: 4.0}}
        self.item_ratings = {10: {1: 3.0}, 11: {2: 4.0}, 12: {2: 5.0},
                             13: {2: 5.0}, 14: {1: 2.0}}
        self.calls = []
        self.scores = {10: 0.8, 11: 0.95, 12: 0.5, 13: 0.9, 14: 0.4}

    def recommend_items(self, user_id, n_items=10, candidate_items=None):
        self.calls.append((user_id, n_items, list(candidate_items)))
        return sorted(candidate_items, key=lambda i: (-self.scores[i], i))[:n_items]

    def predict_rating(self, user_id, item_id):
        return self.scores.get(item_id, 3.0)


def sample_test():
    return pd.DataFrame({
        "userId": [1, 1, 1, 2, 2, 3],
        "movieId": [12, 99, 14, 13, 10, 11],
        "rating": [5.0, 5.0, 1.0, 5.0, 1.0, 5.0],
    })


class TestOfflineMetrics(unittest.TestCase):
    def test_metric_definitions(self):
        recommended, relevant = [1, 2, 3], {2, 4}
        self.assertAlmostEqual(precision_at_k(recommended, relevant, 3), 1 / 3)
        self.assertAlmostEqual(recall_at_k(recommended, relevant, 3), 1 / 2)
        self.assertAlmostEqual(ndcg_at_k(recommended, relevant, 3),
                               (1 / 1.584962500721156) / (1 + 1 / 1.584962500721156))
        self.assertAlmostEqual(mrr_at_k(recommended, relevant, 3), 0.5)
        self.assertAlmostEqual(f1_at_k(1 / 3, 1 / 2), 0.4)

    def test_rmse_and_mae(self):
        self.assertAlmostEqual(rmse([1, 3], [2, 2]), 1)
        self.assertAlmostEqual(mae([1, 3], [2, 2]), 1)

    def test_full_catalog_includes_nonrelevant_items_and_excludes_train_seen(self):
        rec = FakeRecommender()
        result = OptimizedLightningEvaluator(k_values=[1, 2, 3]).ranking_evaluation(
            rec, sample_test(), sample_users=10, candidate_mode="full_catalog"
        )
        self.assertEqual(result["ranking_protocol"], "full_catalog")
        self.assertEqual(result["evaluated_users"], 2)
        self.assertEqual(result["eligible_users"], 2)
        self.assertEqual(result["excluded_cold_test_positives"], 1)
        self.assertEqual(result["excluded_cold_test_users"], 1)
        self.assertEqual(len(rec.calls), 2)  # once per user, NOT once per k
        for user, n, candidates in rec.calls:
            self.assertEqual(n, 3)
            self.assertEqual(len(candidates), 4)
            self.assertEqual(set(candidates), set(rec.item_ratings) - set(rec.user_ratings[user]))
            self.assertNotIn(99, candidates)
        # User 1: item 12 is relevant but two other items outrank it.
        self.assertAlmostEqual(result["recall@1"], 0.5)
        self.assertAlmostEqual(result["recall@3"], 1.0)

    def test_sampled_protocol_is_labeled_and_can_make_ranking_easier(self):
        only_user1 = sample_test()[sample_test().userId == 1]
        rec1 = FakeRecommender()
        full = OptimizedLightningEvaluator(k_values=[1]).ranking_evaluation(
            rec1, only_user1, candidate_mode="full_catalog"
        )
        rec2 = FakeRecommender()
        sampled = OptimizedLightningEvaluator(k_values=[1]).ranking_evaluation(
            rec2, only_user1, candidate_mode="sampled_candidates", candidate_sample_size=0
        )
        self.assertEqual(full["precision@1"], 0.0)
        self.assertEqual(sampled["precision@1"], 1.0)
        self.assertEqual(sampled["ranking_protocol"], "sampled_candidates")
        self.assertEqual(rec2.calls[0][2], [12])

    def test_reproducible_sampled_candidates(self):
        x = FakeRecommender()
        y = FakeRecommender()
        evaluator = OptimizedLightningEvaluator(k_values=[1, 3])
        a = evaluator.ranking_evaluation(x, sample_test(), sample_users=2,
                                         candidate_mode="sampled_candidates", candidate_sample_size=2)
        b = evaluator.ranking_evaluation(y, sample_test(), sample_users=2,
                                         candidate_mode="sampled_candidates", candidate_sample_size=2)
        self.assertEqual(a, b)
        self.assertEqual(x.calls, y.calls)

    def test_no_eligible_users_reported_not_crashed(self):
        test = pd.DataFrame({"userId": [3], "movieId": [11], "rating": [5.0]})
        res = OptimizedLightningEvaluator(k_values=[5]).ranking_evaluation(
            FakeRecommender(), test, candidate_mode="full_catalog"
        )
        self.assertEqual(res["evaluated_users"], 0)
        self.assertEqual(res["ndcg@5"], 0.0)

    def test_validation(self):
        e = OptimizedLightningEvaluator(k_values=[1])
        with self.assertRaises(ValueError):
            e.ranking_evaluation(FakeRecommender(), sample_test(), candidate_mode="invalid")
        with self.assertRaises(ValueError):
            OptimizedLightningEvaluator(k_values=[0])
        with self.assertRaises(ValueError):
            e.ranking_evaluation(FakeRecommender(), sample_test(), sample_users=0)
        with self.assertRaises(ValueError):
            e.rating_evaluation(FakeRecommender(), sample_test(), sample_size=0)

    def test_rating_evaluation_explicit_sample_and_cold_item_counts(self):
        e = OptimizedLightningEvaluator()
        result = e.rating_evaluation(FakeRecommender(), sample_test(), sample_size=None)
        self.assertEqual(result["rating_protocol"], "full_test")
        self.assertEqual(result["sample_size"], 6)
        self.assertGreater(result["cold_item_interactions"], 0)
        self.assertGreater(result["cold_user_interactions"], 0)


class TestDataSplit(unittest.TestCase):
    @staticmethod
    def frame():
        return pd.DataFrame({
            "userId": [1, 1, 1, 2, 2, 2],
            "movieId": [10, 11, 12, 10, 11, 13],
            "rating": [5, 4, 3, 2, 5, 4],
            "timestamp": [1, 2, 2, 3, 4, 5],
        })

    def test_global_temporal_no_future_train_and_tie_preserved(self):
        train, test = split_ratings(self.frame(), test_size=0.65, strategy="global_temporal")
        self.assertLess(train.timestamp.max(), test.timestamp.min())
        self.assertTrue(set(train.timestamp).isdisjoint(set(test.timestamp)))
        self.assertEqual(len(train) + len(test), 6)

    def test_random_split_disjoint_and_reproducible(self):
        a, b = split_ratings(self.frame(), test_size=0.33, strategy="random", random_state=11)
        c, d = split_ratings(self.frame(), test_size=0.33, strategy="random", random_state=11)
        self.assertTrue(set(a.index).isdisjoint(set(b.index)))
        self.assertEqual(set(a.index), set(c.index))
        self.assertEqual(set(b.index), set(d.index))

    def test_duplicate_interaction_rejected(self):
        df = pd.concat([self.frame(), self.frame().iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "Duplicate user-item"):
            split_ratings(df)

    def test_temporal_missing_timestamp_rejected(self):
        with self.assertRaisesRegex(ValueError, "timestamp"):
            split_ratings(self.frame().drop(columns="timestamp"), strategy="global_temporal")

    def test_temporal_all_same_timestamps_rejected(self):
        df = self.frame()
        df["timestamp"] = 1
        with self.assertRaisesRegex(ValueError, "nonempty temporal"):
            split_ratings(df, strategy="global_temporal")


if __name__ == "__main__":
    unittest.main()
