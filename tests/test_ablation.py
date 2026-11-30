"""Unit tests for inference-time ablations, no external datasets required."""
import unittest
import contextlib
import io

import pandas as pd

from src.ablation import ABLATION_MODELS, RecommenderComponentView
from run_ablation import evaluate_components, parse_args


class DummyMF:
    def predict(self, user, item):
        return 4.0 if item == 12 else 2.0


class DummyFittedRecommender:
    _is_fitted = True
    def __init__(self):
        self.user_ratings = {1: {10: 5.0}, 2: {11: 4.0}}
        self.item_ratings = {10: {1: 5.0}, 11: {2: 4.0}, 12: {2: 5.0}, 13: {2: 3.0}}
        self.mf_model = DummyMF()

    def baseline_predict(self, user, item):
        return 2.5 if item == 12 else 3.0

    def collaborative_filtering_predict(self, user, item):
        return 4.5 if item == 12 else 2.0

    def predict_rating(self, user, item):
        return 4.2 if item == 12 else 2.7


class TestAblation(unittest.TestCase):
    def setUp(self):
        self.model = DummyFittedRecommender()

    def test_components_dispatch_correctly(self):
        actual = {
            name: RecommenderComponentView(self.model, name).predict_rating(1, 12)
            for name in ABLATION_MODELS
        }
        self.assertEqual(actual, {
            "baseline": 2.5, "casm_cf": 4.5, "mf": 4.0, "hybrid": 4.2
        })

    def test_unknown_component_or_unfitted_rejected(self):
        with self.assertRaises(ValueError):
            RecommenderComponentView(self.model, "mystery")
        self.model._is_fitted = False
        with self.assertRaises(RuntimeError):
            RecommenderComponentView(self.model, "mf")

    def test_seen_items_never_recommended_and_ties_deterministic(self):
        view = RecommenderComponentView(self.model, "baseline")
        items = view.recommend_items(1, n_items=10, candidate_items=[13, 12, 10, 13, 11])
        self.assertEqual(items, [11, 13, 12])
        self.assertEqual(len(items), len(set(items)))
        self.assertEqual(view.recommend_items(999, candidate_items=[11]), [])

    def test_comparison_uses_identical_split_and_candidate_protocol(self):
        test = pd.DataFrame({"userId": [1, 2, 1, 2],
                             "movieId": [12, 12, 13, 10],
                             "rating": [5.0, 4.0, 2.0, 1.0]})
        config = {"k_values": [5, 10], "relevance_threshold": 4.0,
                  "candidate_sample_size": 2}
        outputs = evaluate_components(self.model, test, config, ranking_users=2,
                                      rating_sample_size=4, ranking_mode="full_catalog")
        self.assertEqual([row["model"] for row in outputs], list(ABLATION_MODELS))
        self.assertEqual({row["rating_sample_size"] for row in outputs}, {4})
        self.assertEqual({row["ranking_evaluated_users"] for row in outputs}, {2})
        self.assertEqual({row["ranking_ranking_protocol"] for row in outputs}, {"full_catalog"})
        self.assertEqual({row["ranking_average_candidates"] for row in outputs}, {3.0})

    def test_cli_rejects_invalid_sizes(self):
        for option in ("--ranking-users", "--rating-sample-size", "--max-epochs"):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args([option, "0"])


if __name__ == "__main__":
    unittest.main()
