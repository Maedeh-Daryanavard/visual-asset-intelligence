"""Tests for missing recommendation prediction policies."""

import math

import pytest

from visual_asset_intelligence.recommendation.missing import (
    resolve_missing_predictions,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationWeights,
)


def resolve(**overrides):
    arguments = {
        "weights": RecommendationWeights(),
        "aesthetic_available": True,
        "context_available": True,
        "context_active": True,
        "policy": "redistribute",
    }

    arguments.update(overrides)

    return resolve_missing_predictions(**arguments)


def test_complete_prediction():
    result = resolve()

    assert not result.excluded
    assert result.missing_components == ()
    assert result.reason is None

    assert result.effective_weights.retrieval == pytest.approx(0.6)
    assert result.effective_weights.aesthetic == pytest.approx(0.25)
    assert result.effective_weights.context == pytest.approx(0.15)


def test_missing_aesthetic():
    result = resolve(aesthetic_available=False)

    assert not result.excluded
    assert result.missing_components == ("aesthetic",)
    assert result.reason == "weights_redistributed"

    assert result.effective_weights.retrieval == pytest.approx(0.8)
    assert result.effective_weights.aesthetic == 0.0
    assert result.effective_weights.context == pytest.approx(0.2)


def test_missing_context():
    result = resolve(context_available=False)

    assert not result.excluded
    assert result.missing_components == ("context",)

    assert result.effective_weights.retrieval == pytest.approx(0.6 / 0.85)
    assert result.effective_weights.aesthetic == pytest.approx(0.25 / 0.85)
    assert result.effective_weights.context == 0.0


def test_all_predictions_missing():
    result = resolve(
        aesthetic_available=False,
        context_available=False,
    )

    assert not result.excluded

    assert result.missing_components == (
        "aesthetic",
        "context",
    )

    assert result.effective_weights.retrieval == 1.0
    assert result.effective_weights.aesthetic == 0.0
    assert result.effective_weights.context == 0.0


def test_inactive_context_is_not_missing():
    result = resolve(
        context_active=False,
        context_available=False,
    )

    assert not result.excluded
    assert result.missing_components == ()
    assert result.reason is None
    assert result.effective_weights.context == 0.0


def test_zero_weight_aesthetic_is_not_missing():
    result = resolve(
        weights=RecommendationWeights(
            retrieval=1,
            aesthetic=0,
            context=0,
        ),
        aesthetic_available=False,
        context_available=False,
        policy="exclude",
    )

    assert not result.excluded
    assert result.missing_components == ()


def test_exclude_missing_aesthetic():
    result = resolve(
        aesthetic_available=False,
        policy="exclude",
    )

    assert result.excluded
    assert result.effective_weights is None
    assert result.missing_components == ("aesthetic",)
    assert result.reason == "missing_required_prediction"


def test_exclude_missing_context():
    result = resolve(
        context_available=False,
        policy="exclude",
    )

    assert result.excluded
    assert result.missing_components == ("context",)


def test_exclude_all_missing():
    result = resolve(
        aesthetic_available=False,
        context_available=False,
        policy="exclude",
    )

    assert result.excluded

    assert result.missing_components == (
        "aesthetic",
        "context",
    )


def test_exclude_complete_prediction():
    result = resolve(policy="exclude")

    assert not result.excluded
    assert result.effective_weights is not None


def test_exclude_inactive_context():
    result = resolve(
        context_active=False,
        context_available=False,
        policy="exclude",
    )

    assert not result.excluded


def test_aesthetic_only_missing():
    result = resolve(
        weights=RecommendationWeights(
            retrieval=0,
            aesthetic=1,
            context=0,
        ),
        aesthetic_available=False,
    )

    assert result.excluded
    assert result.effective_weights is None
    assert result.reason == "no_available_weighted_criteria"


def test_context_only_missing():
    result = resolve(
        weights=RecommendationWeights(
            retrieval=0,
            aesthetic=0,
            context=1,
        ),
        context_available=False,
    )

    assert result.excluded
    assert result.reason == "no_available_weighted_criteria"


def test_context_only_inactive():
    with pytest.raises(ValueError):
        resolve(
            weights=RecommendationWeights(
                retrieval=0,
                aesthetic=0,
                context=1,
            ),
            context_active=False,
        )


def test_invalid_policy():
    with pytest.raises(ValueError):
        resolve(policy="invalid")


@pytest.mark.parametrize(
    "aesthetic_available",
    [True, False],
)
@pytest.mark.parametrize(
    "context_available",
    [True, False],
)
@pytest.mark.parametrize(
    "context_active",
    [True, False],
)
def test_effective_weights_sum_to_one(
    aesthetic_available,
    context_available,
    context_active,
):
    result = resolve(
        aesthetic_available=aesthetic_available,
        context_available=context_available,
        context_active=context_active,
    )

    weights = result.effective_weights

    assert math.fsum(
        [
            weights.retrieval,
            weights.aesthetic,
            weights.context,
        ]
    ) == pytest.approx(1.0)


def test_original_weights_not_modified():
    weights = RecommendationWeights()

    original = weights.model_dump()

    resolve(
        weights=weights,
        aesthetic_available=False,
        context_available=False,
    )

    assert weights.model_dump() == original


def test_non_normalized_input_weights():
    result = resolve(
        weights=RecommendationWeights(
            retrieval=0.8,
            aesthetic=0.6,
            context=0.4,
        ),
        aesthetic_available=False,
    )

    assert result.effective_weights.retrieval == pytest.approx(2 / 3)

    assert result.effective_weights.context == pytest.approx(1 / 3)
