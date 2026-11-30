"""Controlled component ablation using ONE pre-trained thesis recommender.

These are inference-time component comparisons, not four independently trained
or independently tuned models. CASM_CF includes a baseline fallback whenever
no usable neighbor rated an item. All variants share the same training split,
full/sampled candidate protocol, selected users, and test-rating sample.
"""
from typing import List, Optional

import numpy as np


ABLATION_MODELS = ("baseline", "casm_cf", "mf", "hybrid")


class RecommenderComponentView:
    """Expose the same offline evaluator interface for one scoring component."""

    def __init__(self, fitted_recommender, component: str):
        if component not in ABLATION_MODELS:
            raise ValueError(f"Unknown component {component!r}; choose from {ABLATION_MODELS}")
        if not getattr(fitted_recommender, "_is_fitted", True):
            raise RuntimeError("The recommender must be fitted before ablation")
        self.model = fitted_recommender
        self.component = component
        # Read-only reference to SAME train-history/catalog across all views.
        self.user_ratings = fitted_recommender.user_ratings
        self.item_ratings = fitted_recommender.item_ratings

    def predict_rating(self, user_id: int, item_id: int) -> float:
        user_id, item_id = int(user_id), int(item_id)
        if self.component == "baseline":
            score = self.model.baseline_predict(user_id, item_id)
        elif self.component == "casm_cf":
            # Existing CF scorer uses the baseline when no eligible neighbor rated item.
            score = self.model.collaborative_filtering_predict(user_id, item_id)
        elif self.component == "mf":
            score = self.model.mf_model.predict(user_id, item_id)
        else:
            score = self.model.predict_rating(user_id, item_id)
        return float(np.clip(score, 0.5, 5.0))

    def recommend_items(
        self,
        user_id: int,
        n_items: int = 10,
        candidate_items: Optional[List[int]] = None,
        candidate_sample_size: int = 300,
    ) -> List[int]:
        if n_items <= 0:
            return []
        if user_id not in self.user_ratings:
            return []
        seen = set(self.user_ratings[user_id])
        if candidate_items is None:
            # A convenience default for interactive use. Offline ablation always
            # receives its exact controlled candidate set from the evaluator.
            candidates = sorted(set(self.item_ratings) - seen)
            if len(candidates) > candidate_sample_size:
                rng = np.random.default_rng(42)
                candidates = sorted(int(x) for x in rng.choice(
                    candidates, size=candidate_sample_size, replace=False
                ))
        else:
            candidates = sorted(set(map(int, candidate_items)) - seen)
        scored = [(item, self.predict_rating(user_id, item)) for item in candidates]
        # Explicit tie-break keeps results independent of unordered set iteration.
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [item for item, _ in scored[:n_items]]
