
"""Controlled Pearson CF vs CASM-CF comparison on validation only.

Both methods use:
- The same training data
- Global Top-K neighbor selection
- At least 3 common items
- Mean-centered rating prediction
- The same validation samples and full-catalog ranking protocol

Only the similarity measure differs.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.ablation import RecommenderComponentView
from src.config import DATASET_CONFIGS
from src.evaluation import OptimizedLightningEvaluator, ndcg_at_k
from src.recommender import CompleteThesisRecommender
from run_validation import prepare_frames


SEED = 42
BOOTSTRAP_ROUNDS = 2000


class ControlledCFView(RecommenderComponentView):
    """Same CF prediction method with different similarity measures."""

    def __init__(self, model, similarity_mode):
        super().__init__(model, "casm_cf")

        if similarity_mode not in ("pearson", "casm"):
            raise ValueError("Unknown similarity mode")

        self.similarity_mode = similarity_mode

    @lru_cache(maxsize=2048)
    def find_neighbors(self, user_id):
        if user_id not in self.user_ratings:
            return ()

        ratings_u = self.user_ratings[user_id]
        items_u = set(ratings_u)

        candidates = set()

        for item_id in items_u:
            candidates.update(self.item_ratings[item_id])

        candidates.discard(user_id)

        similarities = []

        for other_user in candidates:
            ratings_v = self.user_ratings[other_user]
            common = items_u & set(ratings_v)

            if len(common) < self.model.casm_engine.min_common_items:
                continue

            if self.similarity_mode == "pearson":
                similarity = (
                    self.model.casm_engine.pearson_similarity(
                        ratings_u,
                        ratings_v,
                        common,
                    )
                )
            else:
                similarity = (
                    self.model.casm_engine.compute_similarity(
                        user_id,
                        other_user,
                        self.user_ratings,
                    )
                )

            if similarity > 0:
                similarities.append((other_user, similarity))

        # Deterministic tie-breaking.
        similarities.sort(
            key=lambda pair: (-pair[1], pair[0])
        )

        return tuple(similarities[:self.model.k_neighbors])

    def predict_rating(self, user_id, item_id):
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

        weighted_sum = 0.0
        weight_sum = 0.0

        for neighbor_id, similarity in self.find_neighbors(user_id):
            rating = self.user_ratings[neighbor_id].get(item_id)

            if rating is None:
                continue

            neighbor_mean = (
                self.model._user_sums[neighbor_id]
                / self.model._user_counts[neighbor_id]
            )

            weighted_sum += similarity * (
                rating - neighbor_mean
            )
            weight_sum += abs(similarity)

        if weight_sum == 0:
            return self.model.baseline_predict(user_id, item_id)

        prediction = user_mean + weighted_sum / weight_sum

        return float(np.clip(prediction, 0.5, 5.0))


def paired_bootstrap(differences, rounds=BOOTSTRAP_ROUNDS):
    """Bootstrap CI for paired mean differences, resampling users."""

    differences = np.asarray(differences, dtype=float)

    if len(differences) == 0:
        raise ValueError("No paired observations available")

    rng = np.random.default_rng(SEED)
    n = len(differences)

    estimates = np.empty(rounds)

    for i in range(rounds):
        indexes = rng.integers(0, n, size=n)
        estimates[i] = differences[indexes].mean()

    lower, upper = np.percentile(estimates, [2.5, 97.5])

    return (
        float(differences.mean()),
        float(lower),
        float(upper),
    )


def main():
    # --------------------------------------------------
    # 1. Configuration and temporal split
    # --------------------------------------------------

    config = DATASET_CONFIGS["100K"].copy()
    config["max_epochs"] = 15

    train, validation, _, split_info = prepare_frames(
        config,
        "global_temporal",
    )

    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Split strategy:", split_info["split_strategy"])

    # --------------------------------------------------
    # 2. Train once using TRAIN ONLY
    # --------------------------------------------------

    model = CompleteThesisRecommender(config).fit(train)

    evaluator = OptimizedLightningEvaluator(
        k_values=config["k_values"],
        relevance_threshold=config["relevance_threshold"],
    )

    views = {
        "pearson_cf": ControlledCFView(model, "pearson"),
        "casm_cf_centered": ControlledCFView(model, "casm"),
    }

    # --------------------------------------------------
    # 3. Aggregate Rating and Ranking evaluation
    # --------------------------------------------------

    results = []

    for name, view in views.items():
        print("\nEvaluating:", name, flush=True)

        rating = evaluator.rating_evaluation(
            view,
            validation,
            sample_size=3000,
        )

        # Evaluate all eligible validation users.
        ranking = evaluator.ranking_evaluation(
            view,
            validation,
            sample_users=10000,
            candidate_mode="full_catalog",
        )

        results.append({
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

    summary = pd.DataFrame(results)

    output = Path("results/casm_comparison")
    output.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        output / "pearson_vs_casm_validation.csv",
        index=False,
    )

    print("\n===== PEARSON VS CASM =====")
    print(summary.to_string(index=False))

    # --------------------------------------------------
    # 4. Identify eligible users for paired evaluation
    # --------------------------------------------------

    catalog = set(map(int, model.item_ratings))

    positive = validation[
        validation["rating"] >= config["relevance_threshold"]
    ]

    positives_by_user = (
        positive.groupby("userId")["movieId"]
        .agg(lambda values: set(map(int, values)))
        .to_dict()
    )

    eligible = {}

    for raw_user, positive_items in positives_by_user.items():
        user_id = int(raw_user)

        if user_id not in model.user_ratings:
            continue

        seen = set(model.user_ratings[user_id])

        relevant = (positive_items - seen) & catalog

        if relevant:
            eligible[user_id] = relevant

    print("\nEligible ranking users:", len(eligible))

    if not eligible:
        print("No eligible users for paired ranking analysis.")
        return

    # --------------------------------------------------
    # 5. Per-user paired Ranking evaluation
    # --------------------------------------------------

    per_user_results = []

    for index, user_id in enumerate(sorted(eligible), start=1):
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

        per_user_results.append(row)

        if index % 20 == 0 or index == len(eligible):
            print(
                f"Paired ranking: {index}/{len(eligible)} users",
                flush=True,
            )

    paired = pd.DataFrame(per_user_results)

    paired.to_csv(
        output / "pearson_casm_per_user.csv",
        index=False,
    )

    # --------------------------------------------------
    # 6. Paired Bootstrap: CASM - Pearson
    # --------------------------------------------------

    differences = (
        paired["casm_cf_centered"].to_numpy()
        - paired["pearson_cf"].to_numpy()
    )

    mean_diff, lower, upper = paired_bootstrap(
        differences
    )

    better = int((differences > 0).sum())
    worse = int((differences < 0).sum())
    equal = int((differences == 0).sum())

    zero_both = int((
        (paired["pearson_cf"] == 0)
        & (paired["casm_cf_centered"] == 0)
    ).sum())

    # Verify consistency with aggregate evaluation.
    for name in views:
        aggregate_ndcg = float(
            summary.loc[summary["model"] == name, "ndcg10"].iloc[0]
        )
        paired_ndcg = float(paired[name].mean())

        if not np.isclose(
            aggregate_ndcg,
            paired_ndcg,
            rtol=1e-8,
            atol=1e-10,
        ):
            raise AssertionError(
                f"Ranking protocol mismatch for {name}: "
                f"aggregate={aggregate_ndcg}, paired={paired_ndcg}"
            )

    bootstrap_summary = pd.DataFrame([{
        "comparison": "casm_cf_centered - pearson_cf",
        "evaluated_users": len(paired),
        "mean_ndcg_difference": mean_diff,
        "ci_lower_95": lower,
        "ci_upper_95": upper,
        "casm_better_users": better,
        "pearson_better_users": worse,
        "equal_users": equal,
        "zero_ndcg_both": zero_both,
        "bootstrap_rounds": BOOTSTRAP_ROUNDS,
    }])

    bootstrap_summary.to_csv(
        output / "pearson_casm_bootstrap.csv",
        index=False,
    )

    # --------------------------------------------------
    # 7. Final report
    # --------------------------------------------------

    print("\n===== PAIRED RANKING ANALYSIS =====")

    print("Evaluated users:", len(paired))
    print("CASM better:", better)
    print("Pearson better:", worse)
    print("Equal:", equal)
    print("Zero NDCG in both:", zero_both)

    print(
        "Mean NDCG difference (CASM - Pearson):",
        round(mean_diff, 6),
    )

    print(
        "95% Bootstrap CI:",
        (round(lower, 6), round(upper, 6)),
    )

    if lower > 0:
        print(
            "Observed bootstrap interval favors CASM."
        )
    elif upper < 0:
        print(
            "Observed bootstrap interval favors Pearson."
        )
    else:
        print(
            "Bootstrap interval includes zero."
        )

    print("\nSaved results to:", output)

    print(
        "\nVALIDATION ONLY. No test data used. "
        "Results are exploratory, not independent confirmation."
    )


if __name__ == "__main__":
    main()
