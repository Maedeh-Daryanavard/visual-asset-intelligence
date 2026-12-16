"""Tests for personalized recommendation scoring and schemas."""

import math
from uuid import uuid4

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.recommendation.normalization import (
    normalize_recommendation_weights,
)
from visual_asset_intelligence.recommendation.personalized_scoring import (
    calculate_personalized_score,
)
from visual_asset_intelligence.schemas.preferences import (
    AttributePreference,
    PreferenceProfile,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
    RecommendationWeights,
)


def make_profile():
    return PreferenceProfile(
        name="Color-focused",
        preferences=[
            AttributePreference(
                attribute_name="ColorHarmony",
                target=0.9,
                importance=1.0,
            )
        ],
    )


def make_request(**overrides):
    values = {
        "retrieval": {
            "query": "beautiful landscape",
            "top_k": 20,
            "candidate_k": 20,
        },
        "aesthetic_model_version": "test-version",
    }

    values.update(overrides)

    return RecommendationRequest(**values)


def make_weights():
    return RecommendationWeights(
        retrieval=0.45,
        aesthetic=0.20,
        context=0.15,
        preference=0.20,
    )


def test_legacy_default_weights():
    request = make_request()

    assert request.weights.retrieval == 0.60
    assert request.weights.aesthetic == 0.25
    assert request.weights.context == 0.15
    assert request.weights.preference == 0.0


def test_inline_profile_defaults():
    request = make_request(preference_profile=make_profile())

    assert request.weights == make_weights()


def test_stored_profile_defaults():
    request = make_request(preference_profile_id=uuid4())

    assert request.weights == make_weights()


def test_custom_weights_preserved():
    weights = RecommendationWeights(
        retrieval=0.2,
        aesthetic=0.1,
        context=0.1,
        preference=0.6,
    )

    request = make_request(
        preference_profile=make_profile(),
        weights=weights,
    )

    assert request.weights == weights


def test_conflicting_profile_sources():
    with pytest.raises(ValidationError):
        make_request(
            preference_profile=make_profile(),
            preference_profile_id=uuid4(),
        )


def test_preference_weight_requires_profile():
    with pytest.raises(ValidationError):
        make_request(weights=make_weights())


def test_preference_only_request():
    request = make_request(
        preference_profile=make_profile(),
        weights=RecommendationWeights(
            retrieval=0.0,
            aesthetic=0.0,
            context=0.0,
            preference=1.0,
        ),
    )

    assert request.weights.preference == 1.0


def test_profile_with_zero_preference_weight():
    request = make_request(
        preference_profile=make_profile(),
        weights=RecommendationWeights(),
    )

    assert request.weights.preference == 0.0


def test_personalized_normalization():
    weights = normalize_recommendation_weights(
        make_weights(),
        preference_active=True,
    )

    assert weights == make_weights()


def test_normalization_without_context():
    weights = normalize_recommendation_weights(
        make_weights(),
        context_active=False,
        preference_active=True,
    )

    assert weights.context == 0.0
    assert weights.preference == pytest.approx(0.20 / 0.85)


def test_inactive_preference_normalization():
    weights = normalize_recommendation_weights(
        make_weights(),
        preference_active=False,
    )

    assert weights.preference == 0.0
    assert weights.retrieval == pytest.approx(0.45 / 0.8)


def test_personalized_score():
    result = calculate_personalized_score(
        retrieval_score=0.85,
        aesthetic_score=0.72,
        context_score=1.0,
        preference_score=0.9,
        weights=make_weights(),
    )

    assert result.final_score == pytest.approx(0.8565)


def test_contribution_consistency():
    result = calculate_personalized_score(
        retrieval_score=0.8,
        aesthetic_score=0.7,
        context_score=0.6,
        preference_score=0.9,
        weights=make_weights(),
    )

    total = math.fsum(
        [
            result.retrieval_contribution,
            result.aesthetic_contribution,
            result.context_contribution,
            result.preference_contribution,
        ]
    )

    assert total == pytest.approx(result.final_score)


def test_perfect_score():
    result = calculate_personalized_score(
        retrieval_score=1.0,
        aesthetic_score=1.0,
        context_score=1.0,
        preference_score=1.0,
        weights=make_weights(),
    )

    assert result.final_score == pytest.approx(1.0)


def test_zero_score():
    result = calculate_personalized_score(
        retrieval_score=0.0,
        aesthetic_score=0.0,
        context_score=0.0,
        preference_score=0.0,
        weights=make_weights(),
    )

    assert result.final_score == 0.0


def test_missing_active_preference():
    with pytest.raises(ValueError):
        calculate_personalized_score(
            retrieval_score=0.8,
            aesthetic_score=0.7,
            context_score=1.0,
            preference_score=None,
            weights=make_weights(),
        )


def test_missing_inactive_preference():
    result = calculate_personalized_score(
        retrieval_score=0.8,
        aesthetic_score=0.7,
        context_score=1.0,
        preference_score=None,
        weights=RecommendationWeights(),
    )

    assert result.preference_contribution == 0.0

    assert result.final_score == pytest.approx(0.60 * 0.8 + 0.25 * 0.7 + 0.15)


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_preference_score(value):
    with pytest.raises(ValueError):
        calculate_personalized_score(
            retrieval_score=0.8,
            aesthetic_score=0.7,
            context_score=1.0,
            preference_score=value,
            weights=make_weights(),
        )


def test_invalid_weight_sum():
    with pytest.raises(ValueError):
        calculate_personalized_score(
            retrieval_score=0.8,
            aesthetic_score=0.7,
            context_score=1.0,
            preference_score=0.9,
            weights=RecommendationWeights(
                retrieval=1.0,
                aesthetic=1.0,
                context=1.0,
                preference=1.0,
            ),
        )


def test_preference_only_score():
    result = calculate_personalized_score(
        retrieval_score=0.8,
        aesthetic_score=None,
        context_score=None,
        preference_score=0.95,
        weights=RecommendationWeights(
            retrieval=0.0,
            aesthetic=0.0,
            context=0.0,
            preference=1.0,
        ),
    )

    assert result.final_score == pytest.approx(0.95)


def test_request_serialization():
    request = make_request(preference_profile=make_profile())

    restored = RecommendationRequest.model_validate_json(request.model_dump_json())

    assert restored == request
