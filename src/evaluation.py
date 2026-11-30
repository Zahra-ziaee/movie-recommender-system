"""Explicit rating and offline top-K evaluation protocols for recommender models.

Ranking protocols:
- full_catalog: rank *every* train-catalog item not seen in training by user.
- sampled_candidates: rank all eligible positive test items plus a fixed seeded
  sample of other unseen train-catalog items. The positive inclusion is label-aware
  and metrics from this protocol are NOT directly comparable to full-catalog metrics.

Only training-catalog items can be scored; test-only (cold item) positives are
reported as out-of-catalog rather than silently added to a candidate universe.
"""
from typing import Dict, List, Set

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def precision_at_k(recommended_items: List[int], relevant_items: Set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(item in relevant_items for item in recommended_items[:k]) / k


def recall_at_k(recommended_items: List[int], relevant_items: Set[int], k: int) -> float:
    if not relevant_items or k <= 0:
        return 0.0
    return sum(item in relevant_items for item in recommended_items[:k]) / len(relevant_items)


def ndcg_at_k(recommended_items: List[int], relevant_items: Set[int], k: int) -> float:
    if k <= 0 or not relevant_items:
        return 0.0
    dcg = sum(
        1.0 / np.log2(i + 2)
        for i, item_id in enumerate(recommended_items[:k])
        if item_id in relevant_items
    )
    ideal_hits = min(len(relevant_items), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return float(dcg / idcg) if idcg else 0.0


def mrr_at_k(recommended_items: List[int], relevant_items: Set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    for i, item_id in enumerate(recommended_items[:k]):
        if item_id in relevant_items:
            return 1.0 / (i + 1)
    return 0.0


def f1_at_k(precision: float, recall: float) -> float:
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


class OptimizedLightningEvaluator:
    """Rating and ranking metrics with explicitly labeled candidate protocols."""

    def __init__(self, k_values=None, relevance_threshold: float = 4.0):
        self.k_values = list(dict.fromkeys(k_values if k_values is not None else [5, 10, 20]))
        if not self.k_values or any(not isinstance(k, int) or k <= 0 for k in self.k_values):
            raise ValueError("k_values must contain positive integers")
        self.relevance_threshold = float(relevance_threshold)

    def rating_evaluation(self, recommender, test_df, sample_size: int = 1000) -> Dict:
        if len(test_df) == 0:
            raise ValueError("No test interactions available for rating evaluation")
        if sample_size is None:
            sample_df = test_df
        elif sample_size > 0:
            sample_df = test_df.sample(n=min(sample_size, len(test_df)), random_state=42)
        else:
            raise ValueError("sample_size must be positive or None")

        actuals, predictions = [], []
        trained_users = recommender.user_ratings
        trained_items = recommender.item_ratings
        cold_user_count = cold_item_count = 0
        segments = {
            name: {"actuals": [], "predictions": []}
            for name in ("warm", "cold_user_only", "cold_item_only", "both_cold")
        }
        for row in sample_df[["userId", "movieId", "rating"]].itertuples(index=False):
            user_id = int(row.userId)
            item_id = int(row.movieId)
            cold_user = user_id not in trained_users
            cold_item = item_id not in trained_items
            cold_user_count += cold_user
            cold_item_count += cold_item
            actual = float(row.rating)
            pred = float(recommender.predict_rating(user_id, item_id))
            actuals.append(actual)
            predictions.append(pred)
            group = ("both_cold" if cold_user and cold_item else
                     "cold_user_only" if cold_user else
                     "cold_item_only" if cold_item else "warm")
            segments[group]["actuals"].append(actual)
            segments[group]["predictions"].append(pred)

        results = {
            "rmse": rmse(actuals, predictions),
            "mae": mae(actuals, predictions),
            "sample_size": len(sample_df),
            "test_rows_available": len(test_df),
            "rating_protocol": "full_test" if len(sample_df) == len(test_df) else "sampled_test",
            "cold_user_interactions": int(cold_user_count),
            "cold_item_interactions": int(cold_item_count),
        }
        for name, values in segments.items():
            n = len(values["actuals"])
            results[f"{name}_count"] = n
            # None (not zero) means no observations, not perfect performance.
            results[f"{name}_rmse"] = rmse(values["actuals"], values["predictions"]) if n else None
            results[f"{name}_mae"] = mae(values["actuals"], values["predictions"]) if n else None
        return results

    @staticmethod
    def _sampled_candidates(catalog_unseen: Set[int], relevant: Set[int], size: int, user_id: int) -> List[int]:
        if size < 0:
            raise ValueError("candidate_sample_size must be nonnegative")
        negatives = sorted(catalog_unseen - relevant)
        rng = np.random.default_rng(42 + int(user_id))
        n = min(size, len(negatives))
        sample = rng.choice(negatives, size=n, replace=False).tolist() if n else []
        return sorted(relevant) + [int(item) for item in sample]

    def ranking_evaluation(
        self,
        recommender,
        test_df,
        sample_users: int = 50,
        candidate_sample_size: int = 300,
        candidate_mode: str = "sampled_candidates",
    ) -> Dict:
        """Offline ranking evaluation (same selected users/candidates across all K).

        Test-positive labels are used to score full-catalog rankings. In sampled
        mode they are ALSO injected into candidates, which creates an easier,
        explicitly labeled evaluation protocol (not full catalog).
        """
        if candidate_mode not in {"full_catalog", "sampled_candidates"}:
            raise ValueError("candidate_mode must be 'full_catalog' or 'sampled_candidates'")
        if sample_users <= 0:
            raise ValueError("sample_users must be positive")
        if candidate_sample_size < 0:
            raise ValueError("candidate_sample_size must be nonnegative")

        catalog = set(int(item) for item in recommender.item_ratings)
        trained_users = set(int(user) for user in recommender.user_ratings)
        positive_test = test_df[test_df["rating"] >= self.relevance_threshold]
        positives_by_user = (
            positive_test.groupby("userId")["movieId"].agg(lambda x: set(map(int, x))).to_dict()
        )

        eligible = {}
        excluded_cold_items = 0
        skipped_cold_users = 0
        for raw_user, test_positives in positives_by_user.items():
            user_id = int(raw_user)
            if user_id not in trained_users:
                skipped_cold_users += 1
                continue
            seen = set(recommender.user_ratings[user_id])
            not_seen = set(test_positives) - seen
            valid = not_seen & catalog
            excluded_cold_items += len(not_seen - catalog)
            if valid:
                eligible[user_id] = valid

        if eligible:
            rng = np.random.default_rng(42)
            selected_users = sorted(
                int(u) for u in rng.choice(
                    sorted(eligible), size=min(sample_users, len(eligible)), replace=False
                ).tolist()
            )
        else:
            selected_users = []

        scores = {
            k: {name: [] for name in ("precision", "recall", "ndcg", "mrr", "f1")}
            for k in self.k_values
        }
        candidate_counts = []
        max_k = max(self.k_values)

        for user_id in selected_users:
            seen = set(int(i) for i in recommender.user_ratings[user_id])
            unseen_catalog = catalog - seen
            relevant = eligible[user_id]
            if candidate_mode == "full_catalog":
                candidates = sorted(unseen_catalog)
            else:
                candidates = self._sampled_candidates(
                    unseen_catalog, relevant, candidate_sample_size, user_id
                )
            candidate_counts.append(len(candidates))
            # Score/rank candidates only once for *all* K. This avoids a
            # potentially expensive repeat CF pass for every requested K.
            recommended = list(recommender.recommend_items(
                user_id, n_items=max_k, candidate_items=candidates
            ))
            if len(recommended) != len(set(recommended)) or not set(recommended).issubset(set(candidates)):
                raise ValueError("Recommender produced duplicate/out-of-candidate items")
            for k in self.k_values:
                precision = precision_at_k(recommended, relevant, k)
                recall = recall_at_k(recommended, relevant, k)
                scores[k]["precision"].append(precision)
                scores[k]["recall"].append(recall)
                scores[k]["ndcg"].append(ndcg_at_k(recommended, relevant, k))
                scores[k]["mrr"].append(mrr_at_k(recommended, relevant, k))
                scores[k]["f1"].append(f1_at_k(precision, recall))

        result = {
            f"{metric}@{k}": float(np.mean(scores[k][metric])) if scores[k][metric] else 0.0
            for k in self.k_values
            for metric in ("precision", "recall", "ndcg", "mrr", "f1")
        }
        result.update({
            "ranking_protocol": candidate_mode,
            "candidate_sample_size": candidate_sample_size if candidate_mode == "sampled_candidates" else "full_catalog",
            "average_candidates": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
            "catalog_size": len(catalog),
            "evaluated_users": len(selected_users),
            "eligible_users": len(eligible),
            "users_with_positive_test": len(positives_by_user),
            "excluded_cold_test_positives": excluded_cold_items,
            "excluded_cold_test_users": skipped_cold_users,
            "relevance_threshold": self.relevance_threshold,
        })
        return result
