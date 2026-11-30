
"""Experimental mean-centered CASM collaborative filtering."""

import numpy as np

from src.ablation import RecommenderComponentView


class MeanCenteredCASMView(RecommenderComponentView):
    """
    Global Top-K CASM with mean-centered rating prediction.

    Uses the same fitted model and CASM neighbor selection.
    Falls back to the existing baseline when necessary.
    """

    def __init__(self, fitted_recommender):
        super().__init__(fitted_recommender, "casm_cf")

    def predict_rating(self, user_id: int, item_id: int) -> float:
        user_id = int(user_id)
        item_id = int(item_id)

        if (
            user_id not in self.user_ratings
            or item_id not in self.item_ratings
        ):
            return self.model.baseline_predict(user_id, item_id)

        user_mean = (
            self.model._user_sums[user_id]
            / self.model._user_counts[user_id]
        )

        neighbors = self.model.find_similar_users(user_id)

        weighted_sum = 0.0
        weight_sum = 0.0

        for neighbor_id, similarity in neighbors:
            rating = self.user_ratings[neighbor_id].get(item_id)

            if rating is None:
                continue

            neighbor_mean = (
                self.model._user_sums[neighbor_id]
                / self.model._user_counts[neighbor_id]
            )

            weighted_sum += similarity * (rating - neighbor_mean)
            weight_sum += abs(similarity)

        if weight_sum == 0:
            return self.model.baseline_predict(user_id, item_id)

        prediction = user_mean + weighted_sum / weight_sum

        return float(np.clip(prediction, 0.5, 5.0))
