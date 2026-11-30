r"""Three-way temporal evaluation with validation-only tuning (no test leakage).

Windows CMD example:
  .venv\Scripts\python.exe run_validation.py --dataset 100K --ranking-users 20
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ablation import RecommenderComponentView
from src.config import DATASET_CONFIGS
from src.data_loader import standardize_columns, sample_if_needed
from src.evaluation import OptimizedLightningEvaluator
from src.recommender import CompleteThesisRecommender
from src.validation import (ColdAwareHybridView, split_train_validation_test,
                            tune_warm_weights)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASET_CONFIGS), default="100K")
    parser.add_argument("--split-strategy", choices=("random", "global_temporal"), default="global_temporal")
    parser.add_argument("--ranking-users", type=int, default=20)
    parser.add_argument("--rating-sample-size", type=int, default=3000)
    parser.add_argument("--validation-sample-size", type=int, default=3000)
    parser.add_argument("--weight-step", type=float, default=0.1)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--output-dir", default="results/validation")
    args = parser.parse_args(argv)
    if any(x <= 0 for x in (args.ranking_users, args.rating_sample_size, args.validation_sample_size)):
        parser.error("Sample counts and ranking-users must be positive")
    if args.max_epochs is not None and args.max_epochs <= 0:
        parser.error("max-epochs must be positive")
    return args


def prepare_frames(config, split_strategy):
    frame = standardize_columns(pd.read_csv(config["data_path"]))
    train, val, test = split_train_validation_test(
        frame, strategy=split_strategy,
        seed=config.get("random_state", 42))
    info = {
        "total_interactions": len(frame), "train_before_sampling": len(train),
        "validation_before_sampling": len(val), "test_before_sampling": len(test),
        "split_strategy": split_strategy,
    }
    if split_strategy == "global_temporal":
        info.update({
            "train_max_timestamp": int(train.timestamp.max()),
            "validation_min_timestamp": int(val.timestamp.min()),
            "validation_max_timestamp": int(val.timestamp.max()),
            "test_min_timestamp": int(test.timestamp.min()),
        })
    train = sample_if_needed(train, config.get("max_train_rows"), config.get("random_state", 42))
    # Deliberately leave val/test intact until the scorer samples identical rows.
    info["train_after_sampling"] = len(train)
    return train, val, test, info


def run_experiment(args):
    config = DATASET_CONFIGS[args.dataset].copy()
    if args.max_epochs is not None:
        config["max_epochs"] = args.max_epochs
    print("Splitting into train (earliest ~60%), validation (~20%), test (latest ~20%).")
    train, val, test, split_info = prepare_frames(config, args.split_strategy)
    print("Split:", split_info, flush=True)
    print("Fitting model on TRAIN ONLY. No validation/test data in model training.")
    model = CompleteThesisRecommender(config).fit(train)
    validation_sample = val.sample(n=min(len(val), args.validation_sample_size), random_state=42)
    tuned = tune_warm_weights(model, validation_sample, step=args.weight_step, min_warm=30)
    print("Validation-only warm weights [baseline, CASM-CF, MF]:", tuned.weights)
    print("Validation warm interactions:", tuned.validation_warm_count)
    if tuned.used_fallback:
        print("WARNING: insufficient warm validation interactions; baseline-only fallback")

    evaluator = OptimizedLightningEvaluator(k_values=config["k_values"],
                                            relevance_threshold=config["relevance_threshold"])

    views = {
        "baseline": RecommenderComponentView(model, "baseline"),
        "casm_cf": RecommenderComponentView(model, "casm_cf"),
        "mf": RecommenderComponentView(model, "mf"),
        "fixed_hybrid": RecommenderComponentView(model, "hybrid"),
        "validation_tuned_cold_aware": ColdAwareHybridView(
            model, tuned.weights
        ),
    }
    rows = []
    for name, view in views.items():
        print("TEST evaluation:", name, flush=True)
        rating = evaluator.rating_evaluation(view, test, sample_size=args.rating_sample_size)
        ranking = evaluator.ranking_evaluation(
            view, test, sample_users=args.ranking_users,
            candidate_mode=config["ranking_mode"],
            candidate_sample_size=config["candidate_sample_size"])
        rows.append({"model": name, **{f"rating_{k}": v for k,v in rating.items()},
                     **{f"ranking_{k}": v for k,v in ranking.items()}})
    summary = pd.DataFrame(rows)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"validation_tuned_{args.dataset.lower()}_{args.split_strategy}.csv"
    json_path = out / f"validation_tuned_{args.dataset.lower()}_{args.split_strategy}.json"
    summary.to_csv(csv_path, index=False)
    metadata = {
        "dataset": args.dataset, "split": split_info,
        "training_epochs": config["max_epochs"],
        "train_only_fitting": True, "selection_uses_only_validation": True,
        "test_not_used_for_selection": True,
        "validation_sample_size": len(validation_sample),
        "validation_warm_count": tuned.validation_warm_count,
        "validation_warm_rmse_selected": (tuned.validation_warm_rmse if np.isfinite(tuned.validation_warm_rmse) else None),
        "candidate_weights_tried": tuned.candidates_tried,
        "warm_weights_baseline_cf_mf": list(tuned.weights),
        "warm_fallback_due_to_insufficient_validation_data": tuned.used_fallback,
        "cold_prediction_strategy": "baseline-only for any test user or item unseen in train",
        "ranking_protocol": config["ranking_mode"],
        "ranking_users_requested": args.ranking_users,
        "rating_sample_size_requested": args.rating_sample_size,
        "notes": [
            "This is a new 60/20/20 split: DO NOT compare metrics directly with earlier 80/20 ablation.",
            "Weight grid optimizes ONLY warm validation RMSE, not ranking NDCG.",
            "No retraining after tuning; model is trained on earliest ~60% only.",
            "Cold fallback uses train-only user/item membership.",
            "Candidate and test sampling seeds are shared across variants.",
            "Small ranking-user counts and cold segments limit generalization.",
        ],
    }
    json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    display = ["model", "rating_rmse", "rating_mae", "rating_warm_rmse",
               "rating_cold_user_only_rmse", "ranking_ndcg@10", "ranking_mrr@10",
               "ranking_evaluated_users"]
    print("\nFINAL HELD-OUT TEST (new 60/20/20 protocol):")
    print(summary[display].to_string(index=False))
    print("Saved:", csv_path, json_path)
    print("CAUTION: TEST results are descriptive, not evidence of statistical significance.")
    return summary


def main(argv=None):
    return run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()
