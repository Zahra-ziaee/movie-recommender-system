"""Analyze A-vs-D CASM ranking errors on validation data only.

A = original CASM-CF, global top-k neighbors, raw ratings.
D = item-specific neighbors, mean-centered ratings.

Run from the repository root:
    .venv\\Scripts\\python.exe -m experiments.analyze_casm_ranks

This script can be computationally expensive: it scores the entire training
catalog for each eligible validation user. No test data is evaluated.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.compare_casm_ranking import ImprovedCASMView
from run_validation import prepare_frames
from src.ablation import RecommenderComponentView
from src.config import DATASET_CONFIGS
from src.recommender import CompleteThesisRecommender


TOP_K = 10
SAMPLE_USERS = 113
SEED = 42


def get_ranking(view, user_id, candidates):
    """Return item -> 1-based full-catalog rank with deterministic tie-breaks."""
    scored = [
        (int(item_id), float(view.predict_rating(user_id, item_id)))
        for item_id in candidates
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return {
        item_id: rank
        for rank, (item_id, _score) in enumerate(scored, start=1)
    }


def ndcg_at_10_from_ranks(rank_lookup, relevant):
    """Standard binary-relevance NDCG@10 for one user."""
    dcg = sum(
        1.0 / np.log2(rank_lookup[item] + 1)
        for item in relevant
        if item in rank_lookup and rank_lookup[item] <= TOP_K
    )
    ideal_count = min(TOP_K, len(relevant))
    if ideal_count == 0:
        return 0.0
    ideal = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return float(dcg / ideal)


def main():
    config = DATASET_CONFIGS["100K"].copy()
    config["max_epochs"] = 15

    train, validation, _test, _split_info = prepare_frames(
        config, "global_temporal"
    )
    print("Train:", len(train))
    print("Validation:", len(validation))

    model = CompleteThesisRecommender(config).fit(train)

    views = {
        "A_global_raw": RecommenderComponentView(model, "casm_cf"),
        "D_item_centered": ImprovedCASMView(model),
    }

    catalog = set(map(int, model.item_ratings))
    positive = validation.loc[
        validation["rating"] >= config["relevance_threshold"]
    ]
    positives_by_user = (
        positive.groupby("userId")["movieId"]
        .agg(lambda values: set(map(int, values)))
        .to_dict()
    )

    eligible = {}
    for raw_user, positives in positives_by_user.items():
        user_id = int(raw_user)
        if user_id not in model.user_ratings:
            continue
        seen = set(map(int, model.user_ratings[user_id]))
        relevant = (positives - seen) & catalog
        if relevant:
            eligible[user_id] = relevant

    user_ids = sorted(eligible)
    if len(user_ids) > SAMPLE_USERS:
        rng = np.random.default_rng(SEED)
        user_ids = sorted(
            map(int, rng.choice(user_ids, size=SAMPLE_USERS, replace=False))
        )

    if not user_ids:
        raise RuntimeError("No eligible warm ranking users on validation.")

    print("Eligible users in this analysis:", len(user_ids))

    user_rows = []
    item_rows = []

    for i, user_id in enumerate(user_ids, start=1):
        seen = set(map(int, model.user_ratings[user_id]))
        candidates = sorted(catalog - seen)
        relevant = eligible[user_id]

        ranks_a = get_ranking(views["A_global_raw"], user_id, candidates)
        ranks_d = get_ranking(views["D_item_centered"], user_id, candidates)

        hits_a = sum(ranks_a[item] <= TOP_K for item in relevant)
        hits_d = sum(ranks_d[item] <= TOP_K for item in relevant)
        ndcg_a = ndcg_at_10_from_ranks(ranks_a, relevant)
        ndcg_d = ndcg_at_10_from_ranks(ranks_d, relevant)

        top_a = {item for item, rank in ranks_a.items() if rank <= TOP_K}
        top_d = {item for item, rank in ranks_d.items() if rank <= TOP_K}

        user_rows.append(
            {
                "userId": user_id,
                "relevant_count": len(relevant),
                "candidate_count": len(candidates),
                "hits_at_10_A": hits_a,
                "hits_at_10_D": hits_d,
                "ndcg10_A": ndcg_a,
                "ndcg10_D": ndcg_d,
                "top10_overlap": len(top_a & top_d),
                "mean_relevant_rank_A": float(np.mean([ranks_a[x] for x in relevant])),
                "mean_relevant_rank_D": float(np.mean([ranks_d[x] for x in relevant])),
            }
        )

        for item_id in sorted(relevant):
            rank_a = ranks_a[item_id]
            rank_d = ranks_d[item_id]
            item_rows.append(
                {
                    "userId": user_id,
                    "movieId": item_id,
                    "rank_A": rank_a,
                    "rank_D": rank_d,
                    "rank_change_D_minus_A": rank_d - rank_a,
                    "hit10_A": rank_a <= TOP_K,
                    "hit10_D": rank_d <= TOP_K,
                }
            )

        if i % 20 == 0 or i == len(user_ids):
            print(f"Ranking analysis: {i}/{len(user_ids)} users", flush=True)

    users = pd.DataFrame(user_rows)
    items = pd.DataFrame(item_rows)

    output = Path("results/casm_comparison")
    output.mkdir(parents=True, exist_ok=True)
    user_path = output / "ranking_user_analysis.csv"
    item_path = output / "ranking_relevant_item_analysis.csv"
    users.to_csv(user_path, index=False)
    items.to_csv(item_path, index=False)

    movement = items["rank_change_D_minus_A"]
    print("\n===== RANK ANALYSIS: A (GLOBAL RAW) vs D (ITEM CENTERED) =====")
    print("Evaluated users:", len(users))
    print("Relevant user-item pairs:", len(items))
    print("NDCG@10 A:", round(float(users["ndcg10_A"].mean()), 6))
    print("NDCG@10 D:", round(float(users["ndcg10_D"].mean()), 6))
    print("Top-10 relevant hits A:", int(items["hit10_A"].sum()))
    print("Top-10 relevant hits D:", int(items["hit10_D"].sum()))
    print("Users with any Top-10 hit A:", int((users["hits_at_10_A"] > 0).sum()))
    print("Users with any Top-10 hit D:", int((users["hits_at_10_D"] > 0).sum()))
    print("Mean relevant rank A:", round(float(items["rank_A"].mean()), 2))
    print("Mean relevant rank D:", round(float(items["rank_D"].mean()), 2))
    print("Relevant items moved up under D:", int((movement < 0).sum()))
    print("Relevant items moved down under D:", int((movement > 0).sum()))
    print("Relevant items unchanged:", int((movement == 0).sum()))
    print("Mean Top-10 overlap:", round(float(users["top10_overlap"].mean()), 2))
    print("Saved:", user_path)
    print("Saved:", item_path)
    print("VALIDATION ONLY - exploratory analysis; no test-set use.")


if __name__ == "__main__":
    main()
