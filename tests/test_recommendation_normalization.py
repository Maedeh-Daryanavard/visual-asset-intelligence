"""Tests for recommendation score normalization."""

import math

import pytest

from visual_asset_intelligence.recommendation.normalization import (
    clip_unit_interval,
    normalize_aesthetic_score,
    normalize_recommendation_weights,
    normalize_rrf_score,
    theoretical_max_rrf_score,
    validate_finite,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationWeights,
)


def test_validate_finite():
    assert validate_finite(0.5, "Score") == 0.5


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_values_rejected(value):
    with pytest.raises(ValueError):
        validate_finite(value, "Score")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-0.5, 0.0),
        (0.0, 0.0),
        (0.4, 0.4),
        (1.0, 1.0),
        (1.5, 1.0),
    ],
)
def test_clip_unit_interval(value, expected):
    assert clip_unit_interval(value) == expected


@pytest.mark.parametrize(
    "rrf_k",
    [1, 10, 30, 60, 100],
)
def test_theoretical_rrf_maximum(rrf_k):
    assert theoretical_max_rrf_score(rrf_k) == pytest.approx(1 / (rrf_k + 1))


@pytest.mark.parametrize(
    "rrf_k",
    [0, -1, 1.5, True],
)
def test_invalid_rrf_constant(rrf_k):
    with pytest.raises(ValueError):
        theoretical_max_rrf_score(rrf_k)


def test_normalize_zero_rrf():
    assert normalize_rrf_score(0.0, 60) == 0.0


def test_normalize_maximum_rrf():
    maximum = theoretical_max_rrf_score(60)

    assert normalize_rrf_score(
        maximum,
        60,
    ) == pytest.approx(1.0)


def test_normalize_typical_rrf():
    assert normalize_rrf_score(
        0.015,
        60,
    ) == pytest.approx(0.915)


def test_normalize_single_modality_rrf():
    score = 1.0 / (60 + 5)

    assert normalize_rrf_score(
        score,
        60,
    ) == pytest.approx(61 / 65)


def test_normalize_multimodal_rrf():
    visual_score = 0.5 / (60 + 1)
    semantic_score = 0.5 / (60 + 3)

    fusion_score = visual_score + semantic_score

    expected = 0.5 + 0.5 * (61 / 63)

    assert normalize_rrf_score(
        fusion_score,
        60,
    ) == pytest.approx(expected)


def test_missing_retrieval_modality():
    fusion_score = 0.5 / (60 + 1)

    assert normalize_rrf_score(
        fusion_score,
        60,
    ) == pytest.approx(0.5)


def test_rrf_order_preserved():
    raw_scores = [
        0.016,
        0.014,
        0.010,
        0.005,
    ]

    normalized = [normalize_rrf_score(score, 60) for score in raw_scores]

    assert normalized == sorted(
        normalized,
        reverse=True,
    )


def test_negative_rrf_rejected():
    with pytest.raises(ValueError):
        normalize_rrf_score(-0.01, 60)


def test_rrf_above_theoretical_maximum():
    with pytest.raises(ValueError):
        normalize_rrf_score(0.02, 60)


def test_rrf_rounding_tolerance():
    maximum = theoretical_max_rrf_score(60)

    score = maximum * (1 + 1e-10)

    assert (
        normalize_rrf_score(
            score,
            60,
        )
        == 1.0
    )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_rrf_rejected(value):
    with pytest.raises(ValueError):
        normalize_rrf_score(value, 60)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-0.08, 0.0),
        (0.0, 0.0),
        (0.32, 0.32),
        (0.76, 0.76),
        (0.95, 0.95),
        (1.0, 1.0),
        (1.07, 1.0),
    ],
)
def test_aesthetic_normalization(value, expected):
    assert normalize_aesthetic_score(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_aesthetic_rejected(value):
    with pytest.raises(ValueError):
        normalize_aesthetic_score(value)


def test_default_weight_normalization():
    normalized = normalize_recommendation_weights(RecommendationWeights())

    assert normalized.retrieval == pytest.approx(0.6)
    assert normalized.aesthetic == pytest.approx(0.25)
    assert normalized.context == pytest.approx(0.15)


def test_custom_weight_normalization():
    weights = RecommendationWeights(
        retrieval=0.8,
        aesthetic=0.6,
        context=0.4,
    )

    normalized = normalize_recommendation_weights(weights)

    assert normalized.retrieval == pytest.approx(0.8 / 1.8)
    assert normalized.aesthetic == pytest.approx(0.6 / 1.8)
    assert normalized.context == pytest.approx(0.4 / 1.8)


def test_disable_context():
    normalized = normalize_recommendation_weights(
        RecommendationWeights(),
        context_active=False,
    )

    assert normalized.retrieval == pytest.approx(0.6 / 0.85)
    assert normalized.aesthetic == pytest.approx(0.25 / 0.85)
    assert normalized.context == 0.0


def test_disable_aesthetic():
    normalized = normalize_recommendation_weights(
        RecommendationWeights(),
        aesthetic_active=False,
    )

    assert normalized.retrieval == pytest.approx(0.8)
    assert normalized.aesthetic == 0.0
    assert normalized.context == pytest.approx(0.2)


def test_retrieval_only():
    normalized = normalize_recommendation_weights(
        RecommendationWeights(),
        aesthetic_active=False,
        context_active=False,
    )

    assert normalized.retrieval == 1.0
    assert normalized.aesthetic == 0.0
    assert normalized.context == 0.0


def test_aesthetic_only():
    normalized = normalize_recommendation_weights(
        RecommendationWeights(),
        retrieval_active=False,
        context_active=False,
    )

    assert normalized.retrieval == 0.0
    assert normalized.aesthetic == 1.0
    assert normalized.context == 0.0


def test_context_only():
    normalized = normalize_recommendation_weights(
        RecommendationWeights(),
        retrieval_active=False,
        aesthetic_active=False,
    )

    assert normalized.retrieval == 0.0
    assert normalized.aesthetic == 0.0
    assert normalized.context == 1.0


def test_all_criteria_disabled():
    with pytest.raises(ValueError):
        normalize_recommendation_weights(
            RecommendationWeights(),
            retrieval_active=False,
            aesthetic_active=False,
            context_active=False,
        )


def test_active_criteria_have_zero_weights():
    weights = RecommendationWeights(
        retrieval=0,
        aesthetic=0,
        context=1,
    )

    with pytest.raises(ValueError):
        normalize_recommendation_weights(
            weights,
            context_active=False,
        )


def test_normalized_weights_sum_to_one():
    normalized = normalize_recommendation_weights(
        RecommendationWeights(
            retrieval=0.71,
            aesthetic=0.29,
            context=0.43,
        )
    )

    total = math.fsum(
        [
            normalized.retrieval,
            normalized.aesthetic,
            normalized.context,
        ]
    )

    assert total == pytest.approx(1.0)


def test_weight_normalization_preserves_input():
    original = RecommendationWeights()

    normalized = normalize_recommendation_weights(
        original,
        context_active=False,
    )

    assert original.context == 0.15
    assert normalized.context == 0.0
