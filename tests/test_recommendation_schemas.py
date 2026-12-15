"""Tests for context-aware recommendation schemas."""

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.schemas.recommendation import (
    RecommendationComponents,
    RecommendationContributions,
    RecommendationRequest,
    RecommendationResponse,
    RecommendationResult,
    RecommendationWeights,
)

ASSET_ID = "a" * 64
MODEL_VERSION = "sha256-test-version"


def make_request(**overrides):
    """Create a valid recommendation request."""
    payload = {
        "retrieval": {
            "query": "A beautiful landscape",
            "top_k": 20,
            "candidate_k": 20,
        },
        "top_k": 5,
        "aesthetic_model_version": MODEL_VERSION,
    }

    payload.update(overrides)

    return RecommendationRequest(**payload)


def make_result(**overrides):
    """Create a valid recommendation result."""
    payload = {
        "asset_id": ASSET_ID,
        "filename": "landscape.jpg",
        "rank": 1,
        "retrieval_rank": 2,
        "retrieval_fusion_score": 0.015,
        "aesthetic_prediction_available": True,
        "overall_aesthetic_score": 0.9,
        "scene_label": "landscape",
        "scene_confidence": 0.95,
        "aesthetic_model_name": "scene-aware-vit",
        "aesthetic_model_version": MODEL_VERSION,
        "components": {
            "retrieval": 0.8,
            "aesthetic": 0.9,
            "context": 1.0,
        },
        "effective_weights": {
            "retrieval": 0.6,
            "aesthetic": 0.25,
            "context": 0.15,
        },
        "contributions": {
            "retrieval": 0.48,
            "aesthetic": 0.225,
            "context": 0.15,
        },
        "recommendation_score": 0.855,
        "explanation": [
            "High aesthetic quality",
            "Target scene matched",
        ],
    }

    payload.update(overrides)

    return RecommendationResult(**payload)


def make_response(**overrides):
    """Create a valid recommendation response."""
    payload = {
        "query": "A beautiful landscape",
        "target_scene": "landscape",
        "requested_weights": RecommendationWeights(),
        "aesthetic_model_name": "scene-aware-vit",
        "aesthetic_model_version": MODEL_VERSION,
        "missing_prediction_policy": "retrieval_only",
        "candidate_count": 20,
        "candidates_with_predictions": 18,
        "candidates_without_predictions": 2,
        "excluded_candidates": 0,
        "count": 1,
        "results": [make_result()],
    }

    payload.update(overrides)

    return RecommendationResponse(**payload)


def test_default_weights():
    weights = RecommendationWeights()

    assert weights.retrieval == 0.6
    assert weights.aesthetic == 0.25
    assert weights.context == 0.15


def test_custom_weights():
    weights = RecommendationWeights(
        retrieval=0.8,
        aesthetic=0.1,
        context=0.1,
    )

    assert weights.retrieval == 0.8


def test_weights_need_not_sum_to_one():
    weights = RecommendationWeights(
        retrieval=0.8,
        aesthetic=0.8,
        context=0.8,
    )

    assert weights.retrieval == 0.8


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_weights(value):
    with pytest.raises(ValidationError):
        RecommendationWeights(retrieval=value)


def test_all_zero_weights_rejected():
    with pytest.raises(ValidationError):
        RecommendationWeights(
            retrieval=0,
            aesthetic=0,
            context=0,
        )


def test_valid_recommendation_request():
    request = make_request()

    assert request.top_k == 5
    assert request.retrieval.top_k == 20
    assert request.target_scene is None
    assert request.aesthetic_model_name == "scene-aware-vit"


def test_target_scene():
    request = make_request(
        target_scene="landscape",
    )

    assert request.target_scene == "landscape"


def test_invalid_scene_rejected():
    with pytest.raises(ValidationError):
        make_request(target_scene="unknown_scene")


@pytest.mark.parametrize("top_k", [0, 101])
def test_invalid_top_k(top_k):
    with pytest.raises(ValidationError):
        make_request(top_k=top_k)


def test_top_k_exceeds_candidate_pool():
    with pytest.raises(ValidationError):
        make_request(top_k=21)


def test_context_only_requires_target_scene():
    with pytest.raises(ValidationError):
        make_request(
            weights={
                "retrieval": 0,
                "aesthetic": 0,
                "context": 1,
            }
        )


def test_context_only_with_target_scene():
    request = make_request(
        target_scene="animal",
        weights={
            "retrieval": 0,
            "aesthetic": 0,
            "context": 1,
        },
    )

    assert request.weights.context == 1


def test_blank_model_version_rejected():
    with pytest.raises(ValidationError):
        make_request(aesthetic_model_version="   ")


def test_missing_model_version_rejected():
    with pytest.raises(ValidationError):
        RecommendationRequest(
            retrieval={
                "query": "Landscape",
                "top_k": 20,
                "candidate_k": 20,
            }
        )


def test_default_missing_prediction_policy():
    request = make_request()

    assert request.missing_prediction_policy == "retrieval_only"


def test_exclude_missing_prediction_policy():
    request = make_request(
        missing_prediction_policy="exclude",
    )

    assert request.missing_prediction_policy == "exclude"


def test_invalid_missing_prediction_policy():
    with pytest.raises(ValidationError):
        make_request(
            missing_prediction_policy="invalid",
        )


def test_nested_metadata_filters():
    request = make_request(
        retrieval={
            "query": "Landscape",
            "top_k": 20,
            "candidate_k": 20,
            "filters": {
                "min_width": 200,
                "orientation": "square",
            },
        }
    )

    assert request.retrieval.filters.min_width == 200
    assert request.retrieval.filters.orientation == "square"


def test_indexed_image_recommendation():
    request = make_request(
        retrieval={
            "asset_id": ASSET_ID,
            "top_k": 20,
            "candidate_k": 20,
        }
    )

    assert request.retrieval.asset_id == ASSET_ID


def test_normalized_components():
    components = RecommendationComponents(
        retrieval=0.8,
        aesthetic=0.9,
        context=1.0,
    )

    assert components.context == 1.0


def test_optional_components():
    components = RecommendationComponents(
        retrieval=0.8,
    )

    assert components.aesthetic is None
    assert components.context is None


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_component_scores(value):
    with pytest.raises(ValidationError):
        RecommendationComponents(
            retrieval=value,
        )


def test_default_contributions():
    contributions = RecommendationContributions()

    assert contributions.retrieval == 0
    assert contributions.aesthetic == 0
    assert contributions.context == 0


def test_valid_result():
    result = make_result()

    assert result.rank == 1
    assert result.retrieval_rank == 2
    assert result.recommendation_score == 0.855


def test_raw_aesthetic_score_can_exceed_one():
    result = make_result(
        overall_aesthetic_score=1.05,
    )

    assert result.overall_aesthetic_score == 1.05


def test_missing_prediction_result():
    result = make_result(
        aesthetic_prediction_available=False,
        overall_aesthetic_score=None,
        scene_label=None,
        scene_confidence=None,
        aesthetic_model_name=None,
        aesthetic_model_version=None,
        components={
            "retrieval": 0.8,
        },
        effective_weights={
            "retrieval": 1,
            "aesthetic": 0,
            "context": 0,
        },
        contributions={
            "retrieval": 0.8,
        },
        recommendation_score=0.8,
    )

    assert result.aesthetic_prediction_available is False
    assert result.components.aesthetic is None


def test_invalid_final_score():
    with pytest.raises(ValidationError):
        make_result(recommendation_score=1.2)


def test_invalid_asset_id():
    with pytest.raises(ValidationError):
        make_result(asset_id="invalid-id")


def test_valid_response():
    response = make_response()

    assert response.candidate_count == 20
    assert response.count == 1


def test_empty_response():
    response = make_response(
        candidate_count=0,
        candidates_with_predictions=0,
        candidates_without_predictions=0,
        count=0,
        results=[],
    )

    assert response.results == []


def test_inconsistent_prediction_counts():
    with pytest.raises(ValidationError):
        make_response(
            candidates_with_predictions=19,
        )


def test_inconsistent_result_count():
    with pytest.raises(ValidationError):
        make_response(count=2)


def test_excluded_candidates_exceed_pool():
    with pytest.raises(ValidationError):
        make_response(excluded_candidates=21)


def test_results_exceed_available_candidates():
    with pytest.raises(ValidationError):
        make_response(excluded_candidates=20)


def test_negative_latency_rejected():
    with pytest.raises(ValidationError):
        make_response(total_latency_ms=-1)


def test_response_serialization():
    response = make_response()

    data = response.model_dump(mode="json")

    assert data["count"] == 1
    assert data["results"][0]["asset_id"] == ASSET_ID
    assert data["results"][0]["recommendation_score"] == 0.855
