
"""Diagnose CASM-CF neighbor coverage on validation data only."""

import numpy as np

from src.config import DATASET_CONFIGS
from src.recommender import CompleteThesisRecommender
from run_validation import prepare_frames


def main():
    config = DATASET_CONFIGS["100K"].copy()

    # Reproduce the previous temporal validation protocol.
    config["max_epochs"] = 15

    train, validation, _, info = prepare_frames(
        config, split_strategy="global_temporal"
    )

    print("Train rows:", len(train))
    print("Validation rows:", len(validation))

    # Fit using TRAIN ONLY.
    model = CompleteThesisRecommender(config).fit(train)

    # Same validation sampling rule as run_validation.py.
    sample = validation.sample(
        n=min(3000, len(validation)),
        random_state=42,
    )

    users = set(model.user_ratings)
    items = set(model.item_ratings)

    warm_mask = (
        sample["userId"].isin(users)
        & sample["movieId"].isin(items)
    )

    warm = sample.loc[warm_mask]

    # Cache selected neighbors per user to avoid repeated searches.
    neighbor_cache = {}

    effective_counts = []
    covered_errors = []
    fallback_errors = []

    for row in warm.itertuples(index=False):
        user_id = int(row.userId)
        item_id = int(row.movieId)
        actual = float(row.rating)

        if user_id not in neighbor_cache:
            neighbor_cache[user_id] = model.find_similar_users(user_id)

        neighbors = neighbor_cache[user_id]

        effective = sum(
            item_id in model.user_ratings[other_user]
            for other_user, similarity in neighbors
        )

        effective_counts.append(effective)

        prediction = model.collaborative_filtering_predict(
            user_id, item_id
        )

        squared_error = (actual - prediction) ** 2

        if effective > 0:
            covered_errors.append(squared_error)
        else:
            fallback_errors.append(squared_error)

    counts = np.asarray(effective_counts, dtype=int)

    print("\n========== CASM DIAGNOSTICS ==========")
    print("Validation sample:", len(sample))
    print("Warm interactions:", len(warm))
    print("Cold interactions:", len(sample) - len(warm))

    if len(warm) == 0:
        print("No warm interactions available.")
        return

    covered = int(np.sum(counts > 0))
    fallback = int(np.sum(counts == 0))

    print("\n--- Neighbor Coverage (Warm only) ---")
    print("Covered predictions:", covered)
    print("Fallback predictions:", fallback)

    print("Coverage percentage:", round(100 * covered / len(warm), 2))
    print("Fallback percentage:", round(100 * fallback / len(warm), 2))

    print("\n--- Effective Neighbors ---")
    print("Mean:", round(float(np.mean(counts)), 3))
    print("Median:", float(np.median(counts)))
    print("Minimum:", int(np.min(counts)))
    print("Maximum:", int(np.max(counts)))

    print("\n--- Neighbor Distribution ---")
    for lower, upper in [(0, 0), (1, 1), (2, 3), (4, 5), (6, 10), (11, 25)]:
        n = int(np.sum((counts >= lower) & (counts <= upper)))
        print(f"{lower}-{upper} neighbors: {n}")

    print("\n--- Prediction Quality ---")
    if covered_errors:
        print(
            "Covered RMSE:",
            round(float(np.sqrt(np.mean(covered_errors))), 4),
        )

    if fallback_errors:
        print(
            "Fallback RMSE:",
            round(float(np.sqrt(np.mean(fallback_errors))), 4),
        )

    print("\nDiagnostic completed using VALIDATION only.")


if __name__ == "__main__":
    main()
