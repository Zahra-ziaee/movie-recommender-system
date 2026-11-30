
"""Unit tests for experimental mean-centered CASM."""

import pytest

from src.experimental_casm import MeanCenteredCASMView


class DummyModel:
    """Small fitted-model substitute for isolated testing."""

    def __init__(self):
        self._is_fitted = True

        self.user_ratings = {
            1: {10: 4.0, 11: 2.0},
            2: {10: 3.0, 11: 3.0, 99: 5.0},
            3: {10: 5.0, 11: 5.0, 99: 3.0},
            4: {77: 4.0},
        }

        self.item_ratings = {}

        for user, ratings in self.user_ratings.items():
            for item, rating in ratings.items():
                self.item_ratings.setdefault(item, {})[user] = rating

        self._user_sums = {
            user: sum(ratings.values())
            for user, ratings in self.user_ratings.items()
        }

        self._user_counts = {
            user: len(ratings)
            for user, ratings in self.user_ratings.items()
        }

    def baseline_predict(self, user_id, item_id):
        return 3.25

    def find_similar_users(self, user_id):
        if user_id == 1:
            return [(2, 0.8), (3, 0.2)]
        return []


@pytest.fixture
def view():
    return MeanCenteredCASMView(DummyModel())


def test_mean_centered_prediction(view):
    prediction = view.predict_rating(1, 99)

    # Target mean = 3
    # Weighted deviations of users 2 and 3 = 0.8
    expected = 3.8

    assert prediction == pytest.approx(expected)


@pytest.mark.parametrize(
    "user_id,item_id",
    [
        (999, 99),
        (1, 999),
    ],
)
def test_cold_start_uses_baseline(view, user_id, item_id):
    assert view.predict_rating(user_id, item_id) == 3.25


def test_missing_effective_neighbors_uses_baseline(view):
    # Item 77 exists but neither selected neighbor rated it.
    assert view.predict_rating(1, 77) == 3.25


def test_recommendation_uses_new_prediction(view):
    recommended = view.recommend_items(
        user_id=1,
        n_items=1,
        candidate_items=[10, 77, 99],
    )

    # Item 10 is already seen.
    # Item 99 has score 3.8 versus fallback 3.25 for 77.
    assert recommended == [99]
