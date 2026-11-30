r"""Compare baseline, CASM-CF, MF, and Hybrid on the same offline split.

Example (Windows CMD):
  .venv\Scripts\python.exe run_ablation.py --dataset 100K --split-strategy global_temporal
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.ablation import ABLATION_MODELS, RecommenderComponentView
from src.config import DATASET_CONFIGS
from src.data_loader import load_thesis_data
from src.evaluation import OptimizedLightningEvaluator
from src.recommender import CompleteThesisRecommender


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASET_CONFIGS), default="100K")
    parser.add_argument("--split-strategy", choices=("random", "global_temporal"), default="global_temporal")
    parser.add_argument("--ranking-mode", choices=("full_catalog", "sampled_candidates"), default=None)
    parser.add_argument("--ranking-users", type=int, default=None,
                        help="Number of eligible test users evaluated; deterministic seed 42")
    parser.add_argument("--rating-sample-size", type=int, default=None,
                        help="Sample size per scoring variant; same test rows for every variant")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="Override MF epochs for quick smoke tests; record this in output")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args(argv)
    if args.ranking_users is not None and args.ranking_users <= 0:
        parser.error("--ranking-users must be positive")
    if args.rating_sample_size is not None and args.rating_sample_size <= 0:
        parser.error("--rating-sample-size must be positive")
    if args.max_epochs is not None and args.max_epochs <= 0:
        parser.error("--max-epochs must be positive")
    return args


def evaluate_components(model, test_df, config, ranking_users, rating_sample_size, ranking_mode):
    """Ablate inference components without refitting or updating interactions."""
    evaluator = OptimizedLightningEvaluator(
        k_values=config["k_values"],
        relevance_threshold=config["relevance_threshold"],
    )
    outputs = []
    for component in ABLATION_MODELS:
        view = RecommenderComponentView(model, component)
        print(f"Evaluating {component} (rating and ranking)...", flush=True)
        rating = evaluator.rating_evaluation(view, test_df, sample_size=rating_sample_size)
        ranking = evaluator.ranking_evaluation(
            view, test_df,
            sample_users=ranking_users,
            candidate_sample_size=config["candidate_sample_size"],
            candidate_mode=ranking_mode,
        )
        row = {"model": component}
        row.update({f"rating_{key}": value for key, value in rating.items()})
        row.update({f"ranking_{key}": value for key, value in ranking.items()})
        outputs.append(row)
    # In addition to the deterministic evaluator, explicitly fail if protocol
    # or eligible / evaluated-user counts differ between variants.
    for key in ("rating_sample_size", "rating_rating_protocol", "ranking_ranking_protocol",
                "ranking_evaluated_users", "ranking_eligible_users", "ranking_average_candidates"):
        if len({str(row[key]) for row in outputs}) != 1:
            raise AssertionError(f"Ablation participants used different {key}")
    return outputs


def main(argv=None):
    args = parse_args(argv)
    config = DATASET_CONFIGS[args.dataset].copy()
    config["split_strategy"] = args.split_strategy
    if args.max_epochs is not None:
        config["max_epochs"] = args.max_epochs
    ranking_users = args.ranking_users or config["ranking_sample_users"]
    rating_sample_size = args.rating_sample_size or config["rating_sample_size"]
    ranking_mode = args.ranking_mode or config["ranking_mode"]

    train_df, test_df, info = load_thesis_data(config)
    print("Dataset:", info)
    print("Training ONE MF model; all component views use this fitted model.")
    model = CompleteThesisRecommender(config).fit(train_df)
    rows = evaluate_components(
        model, test_df, config, ranking_users, rating_sample_size, ranking_mode
    )
    # No incremental updates: offline Test remains unobserved throughout.
    summary = pd.DataFrame(rows)
    summary.insert(1, "dataset", args.dataset)
    summary.insert(2, "split_strategy", args.split_strategy)
    summary.insert(3, "mf_epochs", config["max_epochs"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    basename = f"ablation_{args.dataset.lower()}_{args.split_strategy}_{ranking_mode}"
    csv_path = output_dir / f"{basename}.csv"
    metadata_path = output_dir / f"{basename}.json"
    summary.to_csv(csv_path, index=False)
    metadata = {
        "dataset": args.dataset,
        "dataset_info": info,
        "split_strategy": args.split_strategy,
        "mf_epochs": config["max_epochs"],
        "models": list(ABLATION_MODELS),
        "ranking_mode": ranking_mode,
        "ranking_users_requested": ranking_users,
        "rating_sample_size_requested": rating_sample_size,
        "rating_sampling_seed": 42,
        "ranking_user_sampling_seed": 42,
        "ranking_sampled_negative_seed_per_user": "42 + userId",
        "relevance_threshold": config["relevance_threshold"],
        "inference_only_ablation": True,
        "notes": [
            "Four component views of ONE trained model, not four separately tuned models.",
            "CASM-CF uses the baseline as fallback when no neighbor rated the item.",
            "All variants use the same test rows, selected users and candidates.",
            "Cold-start segments may contain very few examples; inspect counts.",
            "Full-catalog and sampled-candidate NDCG are not directly comparable.",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = ["model", "rating_rmse", "rating_mae", "ranking_ndcg@10", "ranking_mrr@10",
            "rating_warm_count", "rating_cold_user_only_count", "ranking_evaluated_users"]
    cols = [c for c in cols if c in summary.columns]
    print("\nControlled ablation results (same split / samples / candidates):")
    print(summary[cols].to_string(index=False))
    print(f"\nSaved: {csv_path} and {metadata_path}")
    print("CAUTION: low N of evaluated users / cold segments limits generalization.")
    return summary


if __name__ == "__main__":
    main()
