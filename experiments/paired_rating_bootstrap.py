
"""Paired rating evaluation with user-cluster bootstrap.

Compares Pearson, Full CASM, and CASM without Expertise
on ALL warm validation interactions.

The main recommender is not modified.
The test split is not evaluated.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ablate_casm_components import CASMAblationView
from run_validation import prepare_frames
from src.config import DATASET_CONFIGS
from src.recommender import CompleteThesisRecommender


SEED = 42
BOOTSTRAP_ROUNDS = 2000

VARIANTS = {
    "pearson": frozenset(),
    "full_casm": frozenset(
        {"support", "jaccard", "expertise"}
    ),
    "no_expertise": frozenset(
        {"support", "jaccard"}
    ),
}

COMPARISONS = [
    ("full_casm", "pearson"),
    ("no_expertise", "full_casm"),
    ("no_expertise", "pearson"),
]


def main():
    config = DATASET_CONFIGS["100K"].copy()
    config["max_epochs"] = 15

    train, validation, _, split_info = prepare_frames(
        config,
        "global_temporal",
    )

    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Split:", split_info["split_strategy"])

    model = CompleteThesisRecommender(config).fit(train)

    # Keep only ratings where both user and item
    # were observed in the training split.
    known_users = set(model.user_ratings)
    known_items = set(model.item_ratings)

    warm = validation.loc[
        validation["userId"].isin(known_users)
        & validation["movieId"].isin(known_items),
        ["userId", "movieId", "rating"],
    ].copy()

    if warm.empty:
        raise RuntimeError("No warm validation ratings found.")

    warm = warm.sort_values(
        ["userId", "movieId"]
    ).reset_index(drop=True)

    print("\nWarm ratings:", len(warm))
    print("Warm users:", warm["userId"].nunique())

    views = {
        name: CASMAblationView(model, components)
        for name, components in VARIANTS.items()
    }

    # Predict the exact same interactions
    # using all three CF variants.
    for name, view in views.items():
        print(f"Predicting: {name}", flush=True)

        predictions = np.array(
            [
                view.predict_rating(
                    int(row.userId),
                    int(row.movieId),
                )
                for row in warm.itertuples(index=False)
            ],
            dtype=float,
        )

        if not np.all(np.isfinite(predictions)):
            raise AssertionError(
                f"Non-finite predictions for {name}"
            )

        errors = predictions - warm["rating"].to_numpy()

        warm[f"prediction_{name}"] = predictions
        warm[f"absolute_error_{name}"] = np.abs(errors)
        warm[f"squared_error_{name}"] = errors ** 2

    # Aggregate metrics over all warm interactions.
    summary_rows = []

    for name in views:
        squared = warm[f"squared_error_{name}"]
        absolute = warm[f"absolute_error_{name}"]

        summary_rows.append({
            "model": name,
            "warm_rmse": float(np.sqrt(squared.mean())),
            "warm_mae": float(absolute.mean()),
            "warm_interactions": len(warm),
            "warm_users": warm["userId"].nunique(),
        })

    summary = pd.DataFrame(summary_rows)

    print("\n===== ALL-WARM RATING RESULTS =====")
    print(summary.to_string(index=False))

    # Prepare per-user error totals.
    grouped = warm.groupby("userId", sort=True)

    counts = grouped.size().to_numpy()

    squared_totals = {
        name: grouped[f"squared_error_{name}"]
        .sum()
        .to_numpy()
        for name in views
    }

    absolute_totals = {
        name: grouped[f"absolute_error_{name}"]
        .sum()
        .to_numpy()
        for name in views
    }

    # Cluster bootstrap: sample users with replacement.
    # Each sampled user contributes all their ratings.
    rng = np.random.default_rng(SEED)
    n_users = len(counts)

    sampled_indices = rng.integers(
        0,
        n_users,
        size=(BOOTSTRAP_ROUNDS, n_users),
    )

    sampled_counts = counts[sampled_indices].sum(axis=1)

    bootstrap_rmse = {}
    bootstrap_mae = {}

    for name in views:
        bootstrap_rmse[name] = np.sqrt(
            squared_totals[name][sampled_indices]
            .sum(axis=1)
            / sampled_counts
        )

        bootstrap_mae[name] = (
            absolute_totals[name][sampled_indices]
            .sum(axis=1)
            / sampled_counts
        )

    # Paired differences using identical sampled users.
    comparisons = []

    for first, second in COMPARISONS:
        for metric, draws in (
            ("RMSE", bootstrap_rmse),
            ("MAE", bootstrap_mae),
        ):
            values = draws[first] - draws[second]

            point_first = float(
                summary.loc[
                    summary["model"] == first,
                    f"warm_{metric.lower()}",
                ].iloc[0]
            )

            point_second = float(
                summary.loc[
                    summary["model"] == second,
                    f"warm_{metric.lower()}",
                ].iloc[0]
            )

            lower, upper = np.percentile(
                values, [2.5, 97.5]
            )

            comparisons.append({
                "comparison": f"{first} - {second}",
                "metric": metric,
                "point_difference": (
                    point_first - point_second
                ),
                "ci_lower_95": float(lower),
                "ci_upper_95": float(upper),
                "ci_includes_zero": bool(
                    lower <= 0 <= upper
                ),
                "bootstrap_rounds": BOOTSTRAP_ROUNDS,
                "bootstrap_unit": "user",
            })

    bootstrap = pd.DataFrame(comparisons)

    print("\n===== RATING CLUSTER BOOTSTRAP =====")
    print(
        bootstrap.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    output = Path("results/casm_comparison")
    output.mkdir(parents=True, exist_ok=True)

    warm.to_csv(
        output / "rating_warm_predictions_validation.csv",
        index=False,
    )

    summary.to_csv(
        output / "rating_all_warm_summary.csv",
        index=False,
    )

    bootstrap.to_csv(
        output / "rating_user_cluster_bootstrap.csv",
        index=False,
    )

    print("\nSaved results to:", output)
    print(
        "VALIDATION ONLY. "
        "All warm interactions evaluated. "
        "Exploratory analysis."
    )


if __name__ == "__main__":
    main()
