
"""CASM component ablation on MovieLens-100K validation.

Compares Pearson, individual CASM components, leave-one-out
components, and full CASM under an identical CF protocol.

No test-set evaluation and no modifications to the main model.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.compare_pearson_casm import (
    ControlledCFView,
    paired_bootstrap,
)
from run_validation import prepare_frames
from src.config import DATASET_CONFIGS
from src.evaluation import OptimizedLightningEvaluator, ndcg_at_k
from src.recommender import CompleteThesisRecommender


ALL_COMPONENTS = frozenset(
    {"support", "jaccard", "expertise"}
)

VARIANTS = {
    "pearson": frozenset(),
    "support_only": frozenset({"support"}),
    "jaccard_only": frozenset({"jaccard"}),
    "expertise_only": frozenset({"expertise"}),
    "no_support": frozenset({"jaccard", "expertise"}),
    "no_jaccard": frozenset({"support", "expertise"}),
    "no_expertise": frozenset({"support", "jaccard"}),
    "full_casm": ALL_COMPONENTS,
}

COMPARISONS = [
    ("support_only", "pearson"),
    ("jaccard_only", "pearson"),
    ("expertise_only", "pearson"),
    ("full_casm", "no_support"),
    ("full_casm", "no_jaccard"),
    ("full_casm", "no_expertise"),
    ("full_casm", "pearson"),
]


class CASMAblationView(ControlledCFView):
    """Controlled CF view with selected CASM factors enabled."""

    def __init__(self, model, enabled_components):
        super().__init__(model, similarity_mode="pearson")

        self.enabled_components = frozenset(
            enabled_components
        )

        if not self.enabled_components <= ALL_COMPONENTS:
            raise ValueError(
                "Unknown CASM component: "
                f"{self.enabled_components - ALL_COMPONENTS}"
            )

    def component_similarity(
        self,
        user_id,
        other_user,
        ratings_u,
        ratings_v,
        items_u,
        items_v,
        common,
    ):
        engine = self.model.casm_engine

        # Use the original implementation for full CASM.
        # This guarantees an exact reference to src/similarity.py.
        if self.enabled_components == ALL_COMPONENTS:
            return engine.compute_similarity(
                user_id,
                other_user,
                self.user_ratings,
            )

        similarity = engine.pearson_similarity(
            ratings_u,
            ratings_v,
            common,
        )

        if similarity <= 0:
            return 0.0

        support = len(common)

        if "support" in self.enabled_components:
            support_confidence = (
                support
                / (support + engine.shrinkage_lambda)
            )
            similarity *= support_confidence

        if "jaccard" in self.enabled_components:
            union_size = len(items_u | items_v)

            jaccard = (
                support / union_size
                if union_size > 0
                else 0.0
            )

            similarity *= (
                jaccard ** engine.confidence_alpha
            )

        if "expertise" in self.enabled_components:
            expertise_u = min(
                1.0, len(items_u) / 100.0
            )
            expertise_v = min(
                1.0, len(items_v) / 100.0
            )

            expertise_weight = (
                expertise_u * expertise_v
            ) ** engine.expertise_beta

            similarity *= expertise_weight

        return float(similarity)

    @lru_cache(maxsize=4096)
    def find_neighbors(self, user_id):
        if user_id not in self.user_ratings:
            return ()

        ratings_u = self.user_ratings[user_id]
        items_u = set(ratings_u)

        candidates = set()

        for item_id in items_u:
            candidates.update(
                self.item_ratings.get(item_id, {})
            )

        candidates.discard(user_id)

        similarities = []

        for other_user in candidates:
            ratings_v = self.user_ratings[other_user]
            items_v = set(ratings_v)

            common = items_u & items_v

            if (
                len(common)
                < self.model.casm_engine.min_common_items
            ):
                continue

            similarity = self.component_similarity(
                user_id,
                other_user,
                ratings_u,
                ratings_v,
                items_u,
                items_v,
                common,
            )

            if similarity > 0:
                similarities.append(
                    (other_user, similarity)
                )

        # Same neighbor-selection rule for all variants.
        similarities.sort(
            key=lambda pair: (-pair[1], pair[0])
        )

        return tuple(
            similarities[:self.model.k_neighbors]
        )


def get_eligible_users(model, validation, threshold):
    """Identify warm users with relevant train-catalog items."""

    catalog = set(map(int, model.item_ratings))

    positives = validation[
        validation["rating"] >= threshold
    ]

    positives_by_user = (
        positives.groupby("userId")["movieId"]
        .agg(lambda values: set(map(int, values)))
        .to_dict()
    )

    eligible = {}

    for raw_user, positive_items in positives_by_user.items():
        user_id = int(raw_user)

        if user_id not in model.user_ratings:
            continue

        seen = set(model.user_ratings[user_id])

        relevant = (
            positive_items - seen
        ) & catalog

        if relevant:
            eligible[user_id] = relevant

    return catalog, eligible


def evaluate_per_user(
    model,
    views,
    validation,
    config,
):
    """Compute paired NDCG@10 using identical candidate sets."""

    catalog, eligible = get_eligible_users(
        model,
        validation,
        config["relevance_threshold"],
    )

    if not eligible:
        raise RuntimeError(
            "No eligible validation users found."
        )

    rows = []

    for index, user_id in enumerate(
        sorted(eligible),
        start=1,
    ):
        seen = set(model.user_ratings[user_id])
        candidates = sorted(catalog - seen)
        relevant = eligible[user_id]

        row = {"userId": user_id}

        for name, view in views.items():
            recommended = view.recommend_items(
                user_id,
                n_items=max(config["k_values"]),
                candidate_items=candidates,
            )

            row[name] = ndcg_at_k(
                recommended,
                relevant,
                10,
            )

        rows.append(row)

        if index % 20 == 0 or index == len(eligible):
            print(
                f"Paired ranking: {index}/{len(eligible)}",
                flush=True,
            )

    return pd.DataFrame(rows)


def analyze_bootstrap(paired):
    """Estimate paired NDCG differences across users."""

    results = []

    for variant_a, variant_b in COMPARISONS:
        differences = (
            paired[variant_a].to_numpy()
            - paired[variant_b].to_numpy()
        )

        mean_diff, lower, upper = paired_bootstrap(
            differences
        )

        results.append({
            "comparison": f"{variant_a} - {variant_b}",
            "evaluated_users": len(paired),
            "mean_ndcg_difference": mean_diff,
            "ci_lower_95": lower,
            "ci_upper_95": upper,
            "first_better_users": int(
                (differences > 0).sum()
            ),
            "second_better_users": int(
                (differences < 0).sum()
            ),
            "equal_users": int(
                (differences == 0).sum()
            ),
            "ci_includes_zero": bool(
                lower <= 0 <= upper
            ),
        })

    return pd.DataFrame(results)


def main():
    # --------------------------------------------
    # 1. Prepare training and validation data
    # --------------------------------------------

    config = DATASET_CONFIGS["100K"].copy()
    config["max_epochs"] = 15

    train, validation, _, split_info = prepare_frames(
        config,
        "global_temporal",
    )

    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Split strategy:", split_info["split_strategy"])

    # --------------------------------------------
    # 2. Train the shared model once
    # --------------------------------------------

    model = CompleteThesisRecommender(config).fit(
        train
    )

    engine = model.casm_engine

    print("\nCASM configuration:")
    print("Lambda:", engine.shrinkage_lambda)
    print("Alpha:", engine.confidence_alpha)
    print("Beta:", engine.expertise_beta)
    print("Min common:", engine.min_common_items)
    print("K neighbors:", model.k_neighbors)

    evaluator = OptimizedLightningEvaluator(
        k_values=config["k_values"],
        relevance_threshold=config["relevance_threshold"],
    )

    views = {
        name: CASMAblationView(model, components)
        for name, components in VARIANTS.items()
    }

    # --------------------------------------------
    # 3. Aggregate evaluation
    # --------------------------------------------

    summary_rows = []

    for name, view in views.items():
        print(
            f"\nEvaluating: {name}",
            flush=True,
        )

        rating = evaluator.rating_evaluation(
            view,
            validation,
            sample_size=3000,
        )

        ranking = evaluator.ranking_evaluation(
            view,
            validation,
            sample_users=10000,
            candidate_mode="full_catalog",
        )

        summary_rows.append({
            "model": name,
            "warm_rmse": rating["warm_rmse"],
            "warm_mae": rating["warm_mae"],
            "ndcg10": ranking["ndcg@10"],
            "mrr10": ranking["mrr@10"],
            "precision10": ranking["precision@10"],
            "recall10": ranking["recall@10"],
            "evaluated_users": ranking["evaluated_users"],
            "warm_rating_count": rating["warm_count"],
        })

    summary = pd.DataFrame(summary_rows)

    if summary["warm_rating_count"].nunique() != 1:
        raise AssertionError(
            "Rating sample sizes differ between variants."
        )

    if summary["evaluated_users"].nunique() != 1:
        raise AssertionError(
            "Ranking user counts differ between variants."
        )

    output = Path("results/casm_comparison")
    output.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        output / "casm_component_ablation_validation.csv",
        index=False,
    )

    print("\n===== CASM COMPONENT ABLATION =====")
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    # --------------------------------------------
    # 4. Per-user ranking
    # --------------------------------------------

    print("\n===== PER-USER RANKING =====")

    paired = evaluate_per_user(
        model,
        views,
        validation,
        config,
    )

    paired.to_csv(
        output / "casm_component_ablation_per_user.csv",
        index=False,
    )

    # Verify consistency with aggregate ranking.
    for name in views:
        aggregate = float(
            summary.loc[
                summary["model"] == name,
                "ndcg10",
            ].iloc[0]
        )

        per_user_mean = float(
            paired[name].mean()
        )

        if not np.isclose(
            aggregate,
            per_user_mean,
            rtol=1e-8,
            atol=1e-10,
        ):
            raise AssertionError(
                f"NDCG protocol mismatch for {name}: "
                f"aggregate={aggregate}, "
                f"paired={per_user_mean}"
            )

    # --------------------------------------------
    # 5. Paired bootstrap
    # --------------------------------------------

    bootstrap = analyze_bootstrap(paired)

    bootstrap.to_csv(
        output / "casm_component_ablation_bootstrap.csv",
        index=False,
    )

    print("\n===== COMPONENT BOOTSTRAP ANALYSIS =====")
    print(
        bootstrap.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    # --------------------------------------------
    # 6. Reproducibility metadata
    # --------------------------------------------

    metadata = {
        "dataset": "MovieLens-100K",
        "split_strategy": "global_temporal",
        "train_size": len(train),
        "validation_size": len(validation),
        "training_epochs": config["max_epochs"],
        "rating_sample_size": 3000,
        "candidate_mode": "full_catalog",
        "ranking_sample_users_requested": 10000,
        "ranking_evaluated_users": len(paired),
        "k_neighbors": model.k_neighbors,
        "min_common_items": engine.min_common_items,
        "shrinkage_lambda": engine.shrinkage_lambda,
        "confidence_alpha": engine.confidence_alpha,
        "expertise_beta": engine.expertise_beta,
        "components": {
            name: sorted(components)
            for name, components in VARIANTS.items()
        },
        "prediction_method": "mean_centered",
        "neighbor_selection": "global_top_k",
        "uses_test_for_selection": False,
        "interpretation": "exploratory_validation",
    }

    with (
        output / "casm_component_ablation_metadata.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nSaved outputs to:", output)
    print(
        "VALIDATION ONLY - exploratory analysis, "
        "not independent confirmation."
    )


if __name__ == "__main__":
    main()
