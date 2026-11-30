
"""Compare CASM prediction variants on validation only."""

from functools import lru_cache

import numpy as np

from src.config import DATASET_CONFIGS
from src.recommender import CompleteThesisRecommender
from run_validation import prepare_frames


K = 25
SAMPLE_SIZE = 3000


def user_mean(model, user_id):
    return (
        model._user_sums[user_id]
        / model._user_counts[user_id]
    )


def predict_cf(model, user_id, item_id, neighbors, centered=False):
    weighted_sum = 0.0
    weight_sum = 0.0
    effective = 0

    for neighbor_id, similarity in neighbors:
        rating = model.user_ratings[neighbor_id].get(item_id)

        if rating is None:
            continue

        effective += 1

        if centered:
            value = rating - user_mean(model, neighbor_id)
        else:
            value = rating

        weighted_sum += similarity * value
        weight_sum += abs(similarity)

    if weight_sum == 0:
        return model.baseline_predict(user_id, item_id), 0

    prediction = weighted_sum / weight_sum

    if centered:
        prediction += user_mean(model, user_id)

    return float(np.clip(prediction, 0.5, 5.0)), effective


def main():
    config = DATASET_CONFIGS["100K"].copy()
    config["max_epochs"] = 15

    train, validation, _, info = prepare_frames(
        config, "global_temporal"
    )

    print("Train:", len(train))
    print("Validation:", len(validation))

    model = CompleteThesisRecommender(config).fit(train)

    sample = validation.sample(
        n=min(SAMPLE_SIZE, len(validation)),
        random_state=42,
    )

    warm = sample[
        sample["userId"].isin(model.user_ratings)
        & sample["movieId"].isin(model.item_ratings)
    ]

    print("Warm validation interactions:", len(warm))

    @lru_cache(maxsize=None)
    def global_neighbors(user_id):
        return model.find_similar_users(user_id)

    @lru_cache(maxsize=None)
    def item_neighbors(user_id, item_id):
        candidates = model.item_ratings[item_id]

        similarities = []

        for other_user in candidates:
            if other_user == user_id:
                continue

            similarity = model.casm_engine.compute_similarity(
                user_id,
                other_user,
                model.user_ratings,
            )

            if similarity > 0:
                similarities.append((other_user, similarity))

        similarities.sort(key=lambda pair: (-pair[1], pair[0]))
        return similarities[:K]

    variants = {
        "A_global_raw": (False, False),
        "B_global_centered": (False, True),
        "C_item_raw": (True, False),
        "D_item_centered": (True, True),
    }

    results = {
        name: {"errors": [], "absolute": [], "neighbors": []}
        for name in variants
    }

    for row in warm.itertuples(index=False):
        user_id = int(row.userId)
        item_id = int(row.movieId)
        actual = float(row.rating)

        global_n = global_neighbors(user_id)
        item_n = item_neighbors(user_id, item_id)

        for name, (item_specific, centered) in variants.items():
            neighbors = item_n if item_specific else global_n

            prediction, effective = predict_cf(
                model,
                user_id,
                item_id,
                neighbors,
                centered=centered,
            )

            error = actual - prediction

            results[name]["errors"].append(error ** 2)
            results[name]["absolute"].append(abs(error))
            results[name]["neighbors"].append(effective)

    print("\n======= VALIDATION RESULTS =======")

    for name, result in results.items():
        errors = np.asarray(result["errors"])
        absolute = np.asarray(result["absolute"])
        counts = np.asarray(result["neighbors"])

        if not len(errors):
            print(name, ": no warm observations")
            continue

        rmse = float(np.sqrt(np.mean(errors)))
        mae = float(np.mean(absolute))
        coverage = float(np.mean(counts > 0) * 100)
        avg_neighbors = float(np.mean(counts))

        print(f"\n{name}")
        print(f"RMSE: {rmse:.5f}")
        print(f"MAE: {mae:.5f}")
        print(f"Coverage: {coverage:.2f}%")
        print(f"Average effective neighbors: {avg_neighbors:.2f}")

    print("\nValidation-only comparison completed.")


if __name__ == "__main__":
    main()
