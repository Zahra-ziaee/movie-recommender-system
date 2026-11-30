"""Compare original CASM-CF with item-specific, mean-centered CASM-CF.

This is an exploratory experiment using validation data only.
Run from the repository root:
    .venv\\Scripts\\python.exe -m experiments.compare_casm_ranking

A = original CASM-CF (global top-k neighbors, raw ratings)
D = item-specific CASM neighbors, mean-centered ratings
"""

from functools import lru_cache
from pathlib import Path
from time import perf_counter

import pandas as pd

from experiments.compare_casm_variants import predict_cf
from run_validation import prepare_frames
from src.ablation import RecommenderComponentView
from src.config import DATASET_CONFIGS
from src.evaluation import OptimizedLightningEvaluator
from src.recommender import CompleteThesisRecommender


RATING_SAMPLE_SIZE = 3000
RANKING_USERS = 20


class ImprovedCASMView(RecommenderComponentView):
    """CASM with item-specific top-k neighbors and mean-centered prediction.

    This experimental view does not modify the trained recommender.
    """

    def __init__(self, model):
        super().__init__(model, "casm_cf")

    @lru_cache(maxsize=8192)
    def item_neighbors(self, user_id, item_id):
        """Return positive CASM neighbors who actually rated the target item."""
        user_id = int(user_id)
        item_id = int(item_id)

        if user_id not in self.user_ratings:
            return ()
        if item_id not in self.item_ratings:
            return ()

        candidates = self.item_ratings[item_id]
        neighbors = []

        for other_user in candidates:
            other_user = int(other_user)
            if other_user == user_id:
                continue

            similarity = self.model.casm_engine.compute_similarity(
                user_id,
                other_user,
                self.user_ratings,
            )
            if similarity > 0:
                neighbors.append((other_user, similarity))

        neighbors.sort(key=lambda pair: (-pair[1], pair[0]))
        return tuple(neighbors[: self.model.k_neighbors])

    def predict_rating(self, user_id, item_id):
        user_id = int(user_id)
        item_id = int(item_id)

        if (
            user_id not in self.user_ratings
            or item_id not in self.item_ratings
        ):
            return self.model.baseline_predict(user_id, item_id)

        neighbors = self.item_neighbors(user_id, item_id)
        prediction, _effective_neighbors = predict_cf(
            self.model,
            user_id,
            item_id,
            neighbors,
            centered=True,
        )
        return float(prediction)


def main():
    config = DATASET_CONFIGS["100K"].copy()
    config["max_epochs"] = 15

    train, validation, _test, split_info = prepare_frames(
        config, "global_temporal"
    )
    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Split strategy: global_temporal")

    model = CompleteThesisRecommender(config).fit(train)
    evaluator = OptimizedLightningEvaluator(
        k_values=config["k_values"],
        relevance_threshold=config["relevance_threshold"],
    )

    views = {
        "A_global_raw": RecommenderComponentView(model, "casm_cf"),
        "D_item_centered": ImprovedCASMView(model),
    }

    rows = []
    for name, view in views.items():
        print(f"\nEvaluating {name} ...", flush=True)
        started = perf_counter()
        rating = evaluator.rating_evaluation(
            view, validation, sample_size=RATING_SAMPLE_SIZE
        )
        ranking = evaluator.ranking_evaluation(
            view,
            validation,
            sample_users=RANKING_USERS,
            candidate_mode="full_catalog",
        )
        elapsed = perf_counter() - started

        rows.append(
            {
                "variant": name,
                "warm_rmse": rating["warm_rmse"],
                "warm_mae": rating["warm_mae"],
                "ndcg10": ranking["ndcg@10"],
                "mrr10": ranking["mrr@10"],
                "precision10": ranking["precision@10"],
                "recall10": ranking["recall@10"],
                "evaluated_users": ranking["evaluated_users"],
                "warm_count": rating["warm_count"],
                "runtime_seconds": elapsed,
            }
        )

    summary = pd.DataFrame(rows)
    output = Path("results/casm_comparison")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "validation_casm_ranking.csv"
    summary.to_csv(destination, index=False)

    print("\n===== CASM RANKING COMPARISON =====")
    print(summary.to_string(index=False))
    print("\nSaved:", destination)
    print(
        "Note: runtime comparisons may be biased by shared similarity-cache "
        "warming. VALIDATION ONLY; results are exploratory."
    )


if __name__ == "__main__":
    main()
