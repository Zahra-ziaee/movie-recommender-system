"""Loading and splitting MovieLens ratings for offline recommender evaluation."""
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.rename(columns={"user_id": "userId", "item_id": "movieId", "movie_id": "movieId"})
    missing = {"userId", "movieId", "rating"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def compute_dataset_statistics(df: pd.DataFrame) -> Dict:
    n_ratings = len(df)
    n_users = df["userId"].nunique()
    n_items = df["movieId"].nunique()
    density = n_ratings / (n_users * n_items) if n_users and n_items else 0.0
    return {
        "total_ratings": n_ratings,
        "total_users": n_users,
        "total_items": n_items,
        "density": density,
        "sparsity": 1.0 - density,
    }


def sample_if_needed(df: pd.DataFrame, max_rows, random_state: int) -> pd.DataFrame:
    if max_rows is None or len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)


def split_ratings(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42,
                  strategy: str = "random") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split interactions, optionally by ONE global timestamp cutoff.

    global_temporal: every train timestamp is strictly earlier than every test
    timestamp. Ties at the cutoff are held out together. This avoids fitting on
    interactions that occur after test interactions (global future leakage).
    It does not solve cold-start or popularity/distribution shifts.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1")
    if strategy not in {"random", "global_temporal"}:
        raise ValueError("strategy must be 'random' or 'global_temporal'")
    if len(df) < 2:
        raise ValueError("At least two interactions are required")

    # The same user-item label must not appear in both train and test.
    # MovieLens ratings are normally unique; fail loudly rather than leak.
    if df.duplicated(subset=["userId", "movieId"]).any():
        raise ValueError("Duplicate user-item interactions detected; deduplicate before splitting")

    if strategy == "random":
        return train_test_split(df, test_size=test_size, random_state=random_state, shuffle=True)

    if "timestamp" not in df.columns:
        raise ValueError("global_temporal split requires a 'timestamp' column")
    if df["timestamp"].isna().any():
        raise ValueError("global_temporal split requires non-null timestamps")
    chronological = df.sort_values("timestamp", kind="mergesort")
    pivot = int(len(chronological) * (1.0 - test_size))
    pivot = max(1, min(pivot, len(chronological) - 1))
    cutoff = chronological.iloc[pivot]["timestamp"]
    train = chronological[chronological["timestamp"] < cutoff].copy()
    test = chronological[chronological["timestamp"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Cannot form nonempty temporal split with strict timestamp separation")
    return train, test


def load_thesis_data(config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    data_path = Path(config["data_path"])
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    ratings = standardize_columns(pd.read_csv(data_path))
    info = compute_dataset_statistics(ratings)
    strategy = config.get("split_strategy", "random")
    train_df, test_df = split_ratings(
        ratings,
        test_size=config.get("test_size", 0.2),
        random_state=config.get("random_state", 42),
        strategy=strategy,
    )
    info.update({
        "split_strategy": strategy,
        "split_train_rows_before_sampling": len(train_df),
        "split_test_rows_before_sampling": len(test_df),
    })
    if "timestamp" in ratings.columns and strategy == "global_temporal":
        info["train_max_timestamp"] = int(train_df["timestamp"].max())
        info["test_min_timestamp"] = int(test_df["timestamp"].min())

    train_df = sample_if_needed(train_df, config.get("max_train_rows"), config.get("random_state", 42))
    test_df = sample_if_needed(test_df, config.get("max_test_rows"), config.get("random_state", 42))
    info["train_rows_used"] = len(train_df)
    info["test_rows_used"] = len(test_df)
    return train_df, test_df, info
