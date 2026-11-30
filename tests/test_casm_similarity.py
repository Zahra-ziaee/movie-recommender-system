
"""Tests for CASM formula and component ablation."""

import math
from types import SimpleNamespace

import pytest

from src.similarity import CASMSimilarityEngine
from experiments.ablate_casm_components import CASMAblationView


@pytest.fixture
def ratings():
    return {
        1: {10: 5.0, 20: 3.0, 30: 1.0, 40: 4.0},
        2: {10: 4.0, 20: 3.0, 30: 2.0, 50: 5.0},
        3: {10: 1.0, 20: 3.0, 30: 5.0},
        4: {100: 4.0, 200: 5.0, 300: 3.0},
    }


def test_full_casm_formula(ratings):
    engine = CASMSimilarityEngine()

    common = {10, 20, 30}

    pearson = engine.pearson_similarity(
        ratings[1], ratings[2], common
    )

    support = 3 / (3 + 8)
    jaccard = (3 / 5) ** 0.65
    expertise = (0.04 * 0.04) ** 0.35

    expected = pearson * support * jaccard * expertise

    actual = engine.compute_similarity(1, 2, ratings)

    assert actual == pytest.approx(expected, rel=1e-6)


def test_similarity_is_symmetric(ratings):
    engine = CASMSimilarityEngine()

    forward = engine.compute_similarity(1, 2, ratings)
    backward = engine.compute_similarity(2, 1, ratings)

    assert forward == pytest.approx(backward)


def test_minimum_common_items(ratings):
    engine = CASMSimilarityEngine(
        min_common_items=3
    )

    assert engine.compute_similarity(1, 4, ratings) == 0.0

    other = {
        1: {10: 5.0, 20: 4.0, 30: 3.0},
        2: {10: 4.0, 20: 5.0, 40: 2.0},
    }

    assert engine.compute_similarity(1, 2, other) == 0.0


def test_cache_invalidation_after_update(ratings):
    engine = CASMSimilarityEngine()

    before = engine.compute_similarity(1, 2, ratings)

    ratings[1][20] = 1.0
    engine.invalidate_user_cache(1)

    assert (1, 2) not in engine.similarity_cache

    after = engine.compute_similarity(1, 2, ratings)

    assert after != pytest.approx(before)


@pytest.mark.parametrize(
    "components",
    [
        frozenset(),
        frozenset({"support"}),
        frozenset({"jaccard"}),
        frozenset({"expertise"}),
        frozenset({"support", "jaccard"}),
        frozenset({"support", "expertise"}),
        frozenset({"jaccard", "expertise"}),
        frozenset({"support", "jaccard", "expertise"}),
    ],
)
def test_ablation_matches_expected_formula(ratings, components):
    engine = CASMSimilarityEngine()

    items_u = set(ratings[1])
    items_v = set(ratings[2])
    common = items_u & items_v

    factors = {
        "support": 3 / 11,
        "jaccard": (3 / 5) ** 0.65,
        "expertise": (0.04 * 0.04) ** 0.35,
    }

    pearson = engine.pearson_similarity(
        ratings[1], ratings[2], common
    )

    expected = pearson * math.prod(
        factors[name] for name in components
    )

    # Test component calculation independently of
    # the CF model's training procedure.
    view = SimpleNamespace(
        model=SimpleNamespace(casm_engine=engine),
        user_ratings=ratings,
        enabled_components=components,
    )

    actual = CASMAblationView.component_similarity(
        view,
        1,
        2,
        ratings[1],
        ratings[2],
        items_u,
        items_v,
        common,
    )

    assert actual == pytest.approx(expected, rel=1e-6)
