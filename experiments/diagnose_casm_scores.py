
"""Inspect CASM score distributions on validation candidates."""

from collections import Counter

import numpy as np

from src.config import DATASET_CONFIGS
from src.recommender import CompleteThesisRecommender
from src.ablation import RecommenderComponentView
from run_validation import prepare_frames
from experiments.compare_casm_ranking import ImprovedCASMView


def report(name, scores):
    scores = np.asarray(scores, dtype=float)
    unique = np.unique(scores)

    print(f"\n--- {name} ---")
    print("Candidates:", len(scores))
    print("Unique scores:", len(unique))
    print("Score mean:", round(float(scores.mean()), 4))
    print("Score std:", round(float(scores.std()), 4))
    print("At upper bound (5.0):",
          round(float(np.mean(scores >= 5.0) * 100), 2), "%")
    print("At lower bound (0.5):",
          round(float(np.mean(scores <= 0.5) * 100), 2), "%")

    frequencies = Counter(np.round(scores, 6))
    print("Largest tie group:", max(frequencies.values()))
    print("Top repeated scores:", frequencies.most_common(5))


def main():
    config = DATASET_CONFIGS["100K"].copy()
    config["max_epochs"] = 15

    train, validation, _, _ = prepare_frames(
        config, "global_temporal"
    )

    model = CompleteThesisRecommender(config).fit(train)

    original = RecommenderComponentView(model, "casm_cf")
    improved = ImprovedCASMView(model)

    catalog = set(model.item_ratings)
    trained_users = set(model.user_ratings)

    positive = validation[validation["rating"] >= 4.0]
    positives = positive.groupby("userId")["movieId"].apply(set)

    eligible = [
        int(user)
        for user, items in positives.items()
        if user in trained_users
        and (set(items) & catalog - set(model.user_ratings[user]))
    ]

    if not eligible:
        print("No eligible users.")
        return

    # One deterministic eligible validation user.
    user_id = sorted(eligible)[0]

    seen = set(model.user_ratings[user_id])
    candidates = sorted(catalog - seen)

    print("User:", user_id)
    print("Candidate movies:", len(candidates))

    scores_a = [
        original.predict_rating(user_id, item)
        for item in candidates
    ]

    scores_d = [
        improved.predict_rating(user_id, item)
        for item in candidates
    ]

    report("A_original_casm", scores_a)
    report("D_improved_casm", scores_d)

    print("\nValidation candidates only. No test data used.")


if __name__ == "__main__":
    main()
