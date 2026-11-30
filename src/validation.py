"""Leakage-safe temporal validation and a cold-aware, validation-tuned scorer.

Train -> Validation -> Test. Test labels are NEVER used in weight selection.
All predictions from component scorers are clipped to MovieLens's [0.5, 5.0].
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.data_loader import split_ratings


COMPONENTS = ("baseline", "casm_cf", "mf")


def split_train_validation_test(frame: pd.DataFrame, test_fraction: float = 0.2,
                                validation_fraction: float = 0.2,
                                strategy: str = "global_temporal", seed: int = 42):
    """Split without sharing interactions; strict timestamps in temporal mode.

    The fractions are relative to the ORIGINAL dataset. Equal timestamps
    stay on one side of a boundary. Actual sizes may vary slightly.
    """
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1 and
            validation_fraction + test_fraction < 1):
        raise ValueError("Validation and test fractions must be positive and sum to < 1")
    earlier, test = split_ratings(frame, test_size=test_fraction,
                                  random_state=seed, strategy=strategy)
    relative_val = validation_fraction / (1.0 - test_fraction)
    train, validation = split_ratings(earlier, test_size=relative_val,
                                      random_state=seed + 1, strategy=strategy)
    if any(x.empty for x in (train, validation, test)):
        raise ValueError("Train, validation and test must all be nonempty")
    ids = [set(zip(x["userId"], x["movieId"])) for x in (train, validation, test)]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise AssertionError("An interaction belongs to more than one split")
    if strategy == "global_temporal":
        if not (train.timestamp.max() < validation.timestamp.min()
                and validation.timestamp.max() < test.timestamp.min()):
            raise AssertionError("Timestamp ordering violated")
    return train, validation, test


def get_component_matrix(fitted_model, frame: pd.DataFrame):
    """Predict each unique validation/test interaction with three fixed components.

    The caller controls which split is passed. This function NEVER fits models.
    """
    if frame.empty:
        raise ValueError("Cannot score an empty frame")
    y = frame["rating"].to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite target ratings")
    scores = np.empty((len(frame), 3), dtype=float)
    warm_mask = np.empty(len(frame), dtype=bool)
    for row_num, row in enumerate(frame[["userId", "movieId"]].itertuples(index=False)):
        user, item = int(row.userId), int(row.movieId)
        warm_mask[row_num] = user in fitted_model.user_ratings and item in fitted_model.item_ratings
        scores[row_num] = [
            fitted_model.baseline_predict(user, item),
            fitted_model.collaborative_filtering_predict(user, item),
            fitted_model.mf_model.predict(user, item),
        ]
    return y, np.clip(scores, 0.5, 5.0), warm_mask


def weight_grid(step: float = 0.1):
    """Enumerate a reproducible grid on the 3-component weight simplex."""
    divisions = round(1.0 / step)
    if divisions < 1 or not np.isclose(divisions * step, 1.0):
        raise ValueError("step must divide 1.0 exactly")
    for i in range(divisions + 1):
        for j in range(divisions + 1 - i):
            k = divisions - i - j
            yield (i / divisions, j / divisions, k / divisions)


@dataclass(frozen=True)
class TuningResult:
    weights: tuple
    validation_warm_rmse: float
    validation_warm_count: int
    candidates_tried: int
    used_fallback: bool


def tune_warm_weights(fitted_model, validation_frame: pd.DataFrame,
                      step: float = 0.1, min_warm: int = 30):
    """Select weights exclusively on validation warm interactions.

    If insufficient warm validation examples, use a stated baseline-only
    fallback instead of claiming noisy optimized weights are meaningful.
    """
    if min_warm < 1:
        raise ValueError("min_warm must be >= 1")
    y, components, is_warm = get_component_matrix(fitted_model, validation_frame)
    count = int(np.sum(is_warm))
    grid = list(weight_grid(step))
    if count < min_warm:
        return TuningResult((1., 0., 0.), float("nan"), count, len(grid), True)
    selected_y = y[is_warm]
    selected_comp = components[is_warm]
    best_score = float("inf")
    best_weights = (1., 0., 0.)
    for w in grid:
        preds = np.clip(selected_comp @ np.array(w), 0.5, 5.0)
        value = float(np.sqrt(np.mean((selected_y - preds) ** 2)))
        if value < best_score - 1e-12:
            best_score, best_weights = value, w
    return TuningResult(best_weights, best_score, count, len(grid), False)


class ColdAwareHybridView:
    """Validation-tuned warm combination; baseline-only for cold interactions.

    Cold interactions are detected using *train-only* IDs. Test labels never
    affect the gate, candidate universe, or weights.
    """
    def __init__(self, fitted_model, weights):
        w = np.asarray(weights, dtype=float)
        if w.shape != (3,) or not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(), 1):
            raise ValueError("weights must be three nonnegative numbers summing to 1")
        self.model = fitted_model
        self.weights = tuple(map(float, w))
        self.user_ratings = fitted_model.user_ratings
        self.item_ratings = fitted_model.item_ratings

    def predict_rating(self, user_id: int, item_id: int) -> float:
        user, item = int(user_id), int(item_id)
        baseline = float(self.model.baseline_predict(user, item))
        if user not in self.user_ratings or item not in self.item_ratings:
            return float(np.clip(baseline, 0.5, 5.0))
        bw, cw, mw = self.weights
        score = bw * baseline
        if cw:
            score += cw * float(self.model.collaborative_filtering_predict(user, item))
        if mw:
            score += mw * float(self.model.mf_model.predict(user, item))
        return float(np.clip(score, 0.5, 5.0))

    def recommend_items(self, user_id: int, n_items: int = 10,
                        candidate_items: Optional[list] = None,
                        candidate_sample_size: int = 300):
        if n_items <= 0 or user_id not in self.user_ratings:
            return []
        seen = set(self.user_ratings[user_id])
        if candidate_items is None:
            items = sorted(set(self.item_ratings) - seen)
            if len(items) > candidate_sample_size:
                rng = np.random.default_rng(42)
                items = sorted(map(int, rng.choice(items, candidate_sample_size, replace=False)))
        else:
            items = sorted(set(map(int, candidate_items)) - seen)
        return sorted(items, key=lambda item: (-self.predict_rating(user_id, item), item))[:n_items]
