from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from src.matrix_factorization import MatrixFactorizationSGD
from src.similarity import CASMSimilarityEngine


class CompleteThesisRecommender:
    """
    Thesis-based hybrid recommender system.

    Main components:
    - CASM-based collaborative filtering
    - Baseline bias prediction
    - Matrix Factorization with SGD
    - Hybrid CF + MF prediction
    - Incremental cache invalidation
    - Online rating statistics and baseline refresh
    - MF online updates including new user/item IDs

    Updates are approximate online SGD, NOT equivalent to full retraining
    and NOT a complete implementation of the thesis ISSSU algorithm.
    """

    def __init__(self, config: Dict):
        self.config = config

        self.k_neighbors = config.get("k_neighbors", 25)

        self.baseline_weight = config.get("baseline_weight", 0.30)
        self.cf_weight = config.get("cf_weight", 0.35)
        self.mf_weight = config.get("mf_weight", 0.35)

        self.global_mean = 0.0
        self.user_ratings = defaultdict(dict)
        self.item_ratings = defaultdict(dict)

        self.user_biases = {}
        self.item_biases = {}
        self._rating_sum = 0.0
        self._rating_count = 0
        self._user_sums = {}
        self._user_counts = {}
        self._item_sums = {}
        self._item_counts = {}
        self._is_fitted = False

        self.casm_engine = CASMSimilarityEngine(
            cache_size=config.get("cache_size", 200000)
        )

        self.mf_model = MatrixFactorizationSGD(
            n_factors=config.get("n_factors", 25),
            learning_rate=config.get("learning_rate", 0.005),
            reg_lambda=config.get("reg_lambda", 0.02),
            max_epochs=config.get("max_epochs", 15),
            random_state=config.get("random_state", 42),
        )

    def fit(self, train_df: pd.DataFrame):
        required = {"userId", "movieId", "rating"}
        if not required.issubset(train_df.columns):
            raise ValueError(f"Train data requires columns {sorted(required)}")
        if train_df.empty:
            raise ValueError("Train data must not be empty")
        if train_df.duplicated(subset=["userId", "movieId"]).any():
            raise ValueError("Duplicate user-item ratings are not supported")
        if not np.isfinite(train_df["rating"].to_numpy(dtype=float)).all():
            raise ValueError("Ratings must be finite")
        if not train_df["rating"].between(0.5, 5.0).all():
            raise ValueError("Ratings must be between 0.5 and 5.0")

        # Refit is a fresh model: no interactions or CASM cache from prior fit.
        self._is_fitted = False
        self.user_ratings.clear()
        self.item_ratings.clear()
        self.casm_engine.similarity_cache.clear()
        self._rating_sum = float(train_df["rating"].sum())
        self._rating_count = len(train_df)
        self.global_mean = self._rating_sum / self._rating_count

        for row in train_df[["userId", "movieId", "rating"]].itertuples(index=False):
            user_id, item_id, rating = int(row.userId), int(row.movieId), float(row.rating)
            self.user_ratings[user_id][item_id] = rating
            self.item_ratings[item_id][user_id] = rating

        self._compute_biases(train_df)
        print("\nTraining Matrix Factorization model...")
        self.mf_model.fit(train_df)
        print("Matrix Factorization training finished.")
        self._is_fitted = True
        return self

    def _compute_biases(self, train_df: pd.DataFrame) -> None:
        users = train_df.groupby("userId")["rating"].agg(["sum", "count"])
        items = train_df.groupby("movieId")["rating"].agg(["sum", "count"])
        self._user_sums = {int(u): float(row["sum"]) for u, row in users.iterrows()}
        self._user_counts = {int(u): int(row["count"]) for u, row in users.iterrows()}
        self._item_sums = {int(i): float(row["sum"]) for i, row in items.iterrows()}
        self._item_counts = {int(i): int(row["count"]) for i, row in items.iterrows()}
        self._refresh_biases()

    def _refresh_biases(self) -> None:
        # Public dicts remain numerically consistent with the new global mean.
        # Complexity: O(number of users + items) per online interaction.
        # Does NOT refit MF, recompute all similarities, or scan all ratings.
        self.user_biases = {
            u: self._user_sums[u] / self._user_counts[u] - self.global_mean
            for u in self._user_sums
        }
        self.item_biases = {
            i: self._item_sums[i] / self._item_counts[i] - self.global_mean
            for i in self._item_sums
        }

    def baseline_predict(self, user_id: int, item_id: int) -> float:
        prediction = (
            self.global_mean
            + self.user_biases.get(user_id, 0.0)
            + self.item_biases.get(item_id, 0.0)
        )

        return float(np.clip(prediction, 0.5, 5.0))

    def find_similar_users(self, user_id: int) -> List[Tuple[int, float]]:
        if user_id not in self.user_ratings:
            return []

        target_items = set(self.user_ratings[user_id].keys())
        candidate_users = set()

        for item_id in target_items:
            candidate_users.update(self.item_ratings[item_id].keys())

        candidate_users.discard(user_id)

        similarities = []

        for other_user in candidate_users:
            similarity = self.casm_engine.compute_similarity(
                user_id,
                other_user,
                self.user_ratings,
            )

            if similarity > 0:
                similarities.append((other_user, similarity))

        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:self.k_neighbors]

    def collaborative_filtering_predict(self, user_id: int, item_id: int) -> float:
        similar_users = self.find_similar_users(user_id)

        weighted_sum = 0.0
        weight_sum = 0.0

        for other_user, similarity in similar_users:
            if item_id in self.user_ratings[other_user]:
                rating = self.user_ratings[other_user][item_id]
                weighted_sum += similarity * rating
                weight_sum += abs(similarity)

        if weight_sum > 0:
            return float(np.clip(weighted_sum / weight_sum, 0.5, 5.0))

        return self.baseline_predict(user_id, item_id)

    def predict_rating(self, user_id: int, item_id: int) -> float:
        baseline_prediction = self.baseline_predict(user_id, item_id)
        cf_prediction = self.collaborative_filtering_predict(user_id, item_id)
        mf_prediction = self.mf_model.predict(user_id, item_id)

        final_prediction = (
            self.baseline_weight * baseline_prediction
            + self.cf_weight * cf_prediction
            + self.mf_weight * mf_prediction
        )

        return float(np.clip(final_prediction, 0.5, 5.0))

    def recommend_items(
        self,
        user_id: int,
        n_items: int = 10,
        candidate_sample_size: int = 300,
        candidate_items: Optional[List[int]] = None,
    ) -> List[int]:
        """
        Generate top-N item recommendations for a user.

        If candidate_items is provided, recommendations are generated only from
        that candidate set. This is useful for ranking evaluation with relevant
        items + sampled negative items.
        """
        if user_id not in self.user_ratings:
            return []

        seen_items = set(self.user_ratings[user_id].keys())

        if candidate_items is None:
            all_items = list(self.item_ratings.keys())

            candidate_items = [
                item_id for item_id in all_items
                if item_id not in seen_items
            ]

            if len(candidate_items) > candidate_sample_size:
                rng = np.random.default_rng(seed=42)
                candidate_items = rng.choice(
                    candidate_items,
                    size=candidate_sample_size,
                    replace=False,
                ).tolist()
        else:
            candidate_items = [
                int(item_id)
                for item_id in candidate_items
                if int(item_id) not in seen_items
            ]

        if not candidate_items:
            return []

        scored_items = []

        for item_id in candidate_items:
            score = self.predict_rating(user_id, int(item_id))
            scored_items.append((int(item_id), score))

        scored_items.sort(key=lambda x: x[1], reverse=True)

        return [item_id for item_id, _ in scored_items[:n_items]]

    def add_rating_incremental(self, user_id: int, item_id: int, rating: float) -> None:
        """Add or replace one rating and apply an approximate online MF update.

        - An existing (user,item) rating is *replaced*, not counted twice.
        - Baseline means/biases remain consistent with current interactions.
        - CASM pairs involving the user are invalidated.
        - MF supports previously unseen user and item IDs after this update.

        Updating MF by a few SGD steps is NOT equivalent to full retraining,
        especially when a previous rating is changed or a new ID appears.
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before an incremental update")
        user_id, item_id, rating = int(user_id), int(item_id), float(rating)
        if not np.isfinite(rating) or not 0.5 <= rating <= 5.0:
            raise ValueError("Rating must be finite and within [0.5, 5.0]")

        old = self.user_ratings[user_id].get(item_id) if user_id in self.user_ratings else None
        if old == rating:
            return  # Idempotent: repeating the same event is not new evidence.

        is_new_interaction = old is None
        delta = rating - old if old is not None else rating
        self._rating_sum += delta
        if is_new_interaction:
            self._rating_count += 1
        self.global_mean = self._rating_sum / self._rating_count
        self.user_ratings[user_id][item_id] = rating
        self.item_ratings[item_id][user_id] = rating

        self._user_sums[user_id] = self._user_sums.get(user_id, 0.0) + delta
        self._item_sums[item_id] = self._item_sums.get(item_id, 0.0) + delta
        if is_new_interaction:
            self._user_counts[user_id] = self._user_counts.get(user_id, 0) + 1
            self._item_counts[item_id] = self._item_counts.get(item_id, 0) + 1
        self._refresh_biases()
        self.casm_engine.invalidate_user_cache(user_id)

        # Keep the model intercept aligned with the updated running mean.
        # The learned MF factors and biases are then adapted locally via SGD.
        self.mf_model.global_mean = self.global_mean
        self.mf_model.update_single_interaction(
            user_id=user_id, item_id=item_id, rating=rating, n_steps=3
        )
