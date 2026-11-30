
"""Compare four CASM variants on validation only."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATASET_CONFIGS
from src.recommender import CompleteThesisRecommender
from src.evaluation import ndcg_at_k, mrr_at_k
from run_validation import prepare_frames
from experiments.compare_casm_variants import predict_cf

SEED = 42
K = 10
NEIGHBORS = 25
BOOTSTRAP_ROUNDS = 2000

VARIANTS = {
    "A_global_raw": (False, False),
    "B_global_centered": (False, True),
    "C_item_raw": (True, False),
    "D_item_centered": (True, True),
}


def bootstrap_difference(a, b, rounds=BOOTSTRAP_ROUNDS):
    """Paired bootstrap CI for mean(b - a), resampling users."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Paired samples required")

    rng = np.random.default_rng(SEED)
    differences = b - a
    n = len(differences)

    estimates = np.empty(rounds)

    for i in range(rounds):
        indexes = rng.integers(0, n, size=n)
        estimates[i] = differences[indexes].mean()

    return (
        float(differences.mean()),
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
    )


def main():
    config = DATASET_CONFIGS["100K"].copy()
    config["max_epochs"] = 15

    train, validation, _, _ = prepare_frames(
        config, "global_temporal"
    )

    model = CompleteThesisRecommender(config).fit(train)

    catalog = set(map(int, model.item_ratings))
    trained_users = set(map(int, model.user_ratings))

    @lru_cache(maxsize=None)
    def global_neighbors(user_id):
        return tuple(model.find_similar_users(user_id))

    @lru_cache(maxsize=200000)
    def item_neighbors(user_id, item_id):
        similarities = []

        for other_user in model.item_ratings.get(item_id, {}):
            if other_user == user_id:
                continue

            similarity = model.casm_engine.compute_similarity(
                user_id, other_user, model.user_ratings
            )

            if similarity > 0:
                similarities.append((other_user, similarity))

        similarities.sort(key=lambda x: (-x[1], x[0]))
        return tuple(similarities[:NEIGHBORS])

    def score(user_id, item_id, variant):
        item_specific, centered = VARIANTS[variant]

        neighbors = (
            item_neighbors(user_id, item_id)
            if item_specific
            else global_neighbors(user_id)
        )

        prediction, _ = predict_cf(
            model, user_id, item_id, neighbors,
            centered=centered,
        )
        return prediction

    # Exact same validation rating sample for all variants.
    sample = validation.sample(
        n=min(3000, len(validation)),
        random_state=SEED,
    )

    warm = sample[
        sample.userId.isin(trained_users)
        & sample.movieId.isin(catalog)
    ]

    rating_errors = {
        name: [] for name in VARIANTS
    }

    for row in warm.itertuples(index=False):
        for name in VARIANTS:
            prediction = score(
                int(row.userId), int(row.movieId), name
            )
            rating_errors[name].append(
                float(row.rating) - prediction
            )

    positive = validation[validation.rating >= 4.0]
    positives_by_user = (
        positive.groupby("userId")["movieId"]
        .agg(lambda values: set(map(int, values)))
        .to_dict()
    )

    eligible = {}

    for user, positives in positives_by_user.items():
        user = int(user)

        if user not in trained_users:
            continue

        seen = set(model.user_ratings[user])
        relevant = (positives - seen) & catalog

        if relevant:
            eligible[user] = relevant

    rows = []

    for index, user_id in enumerate(sorted(eligible), start=1):
        seen = set(model.user_ratings[user_id])
        candidates = sorted(catalog - seen)
        relevant = eligible[user_id]

        for name in VARIANTS:
            scored = [
                (item, score(user_id, item, name))
                for item in candidates
            ]

            scored.sort(key=lambda x: (-x[1], x[0]))
            recommended = [
                item for item, _ in scored[:K]
            ]

            rows.append({
                "userId": user_id,
                "variant": name,
                "ndcg10": ndcg_at_k(
                    recommended, relevant, K
                ),
                "mrr10": mrr_at_k(
                    recommended, relevant, K
                ),
                "precision10": (
                    len(set(recommended) & relevant) / K
                ),
                "recall10": (
                    len(set(recommended) & relevant)
                    / len(relevant)
                ),
            })

        if index % 10 == 0 or index == len(eligible):
            print(
                f"Evaluated {index}/{len(eligible)} users",
                flush=True,
            )

    ranking = pd.DataFrame(rows)
    summary_rows = []

    for name in VARIANTS:
        errors = np.asarray(rating_errors[name])
        subset = ranking[ranking.variant == name]

        summary_rows.append({
            "variant": name,
            "warm_rmse": np.sqrt(np.mean(errors ** 2)),
            "warm_mae": np.mean(np.abs(errors)),
            "ndcg10": subset.ndcg10.mean(),
            "mrr10": subset.mrr10.mean(),
            "precision10": subset.precision10.mean(),
            "recall10": subset.recall10.mean(),
            "evaluated_users": len(subset),
            "warm_rating_count": len(errors),
        })

    summary = pd.DataFrame(summary_rows)

    pivot = ranking.pivot(
        index="userId",
        columns="variant",
        values="ndcg10",
    )

    baseline = pivot["A_global_raw"].to_numpy()
    comparisons = []

    for name in VARIANTS:
        if name == "A_global_raw":
            continue

        difference, lower, upper = bootstrap_difference(
            baseline, pivot[name].to_numpy()
        )

        comparisons.append({
            "comparison": f"{name} - A_global_raw",
            "mean_ndcg_difference": difference,
            "ci_lower_95": lower,
            "ci_upper_95": upper,
        })

    ci_table = pd.DataFrame(comparisons)

    output = Path("results/casm_comparison")
    output.mkdir(parents=True, exist_ok=True)

    ranking.to_csv(
        output / "all_variants_per_user.csv",
        index=False,
    )
    summary.to_csv(
        output / "all_variants_summary.csv",
        index=False,
    )
    ci_table.to_csv(
        output / "all_variants_bootstrap.csv",
        index=False,
    )

    print("\n===== FOUR-VARIANT COMPARISON =====")
    print(summary.round(5).to_string(index=False))

    print("\n===== PAIRED BOOTSTRAP: NDCG@10 =====")
    print(ci_table.round(5).to_string(index=False))

    print("\nVALIDATION ONLY. No test data used.")


if __name__ == "__main__":
    main()
