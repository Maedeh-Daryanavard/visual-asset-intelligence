"""Unit tests for recommendation configuration service."""

from typing import get_args

import pytest

from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
)
from visual_asset_intelligence.schemas.recommendation import (
    ContextMatchingMode,
    MissingPredictionPolicy,
    RecommendationRequest,
    RecommendationWeights,
    SceneLabel,
)
from visual_asset_intelligence.schemas.recommendation_system import (
    RecommendationConfigResponse,
)
from visual_asset_intelligence.services.recommendation_config import (
    get_recommendation_configuration,
)


@pytest.fixture
def configuration():
    return get_recommendation_configuration()


def test_configuration_response_type(configuration):
    assert isinstance(
        configuration,
        RecommendationConfigResponse,
    )


def test_supported_query_modes(configuration):
    assert set(configuration.supported_query_modes) == {
        "text",
        "indexed_image",
        "hybrid",
    }


def test_supported_scenes(configuration):
    assert set(configuration.supported_scenes) == set(get_args(SceneLabel))

    assert len(configuration.supported_scenes) == 10


def test_supported_context_modes(configuration):
    assert set(configuration.supported_context_modes) == set(
        get_args(ContextMatchingMode)
    )

    assert set(configuration.supported_context_modes) == {
        "exact",
        "confidence_weighted",
    }


def test_supported_missing_prediction_policies(
    configuration,
):
    assert set(configuration.supported_missing_prediction_policies) == set(
        get_args(MissingPredictionPolicy)
    )

    assert set(configuration.supported_missing_prediction_policies) == {
        "retrieval_only",
        "redistribute",
        "exclude",
    }


def test_default_weights(configuration):
    assert configuration.default_weights == RecommendationWeights()

    assert configuration.default_weights.retrieval == (pytest.approx(0.60))

    assert configuration.default_weights.aesthetic == (pytest.approx(0.25))

    assert configuration.default_weights.context == (pytest.approx(0.15))


def test_default_weights_sum(configuration):
    weights = configuration.default_weights

    assert (weights.retrieval + weights.aesthetic + weights.context) == pytest.approx(
        1.0
    )


def test_default_top_k(configuration):
    expected = RecommendationRequest.model_fields["top_k"].default

    assert configuration.default_top_k == expected
    assert configuration.default_top_k == 5


def test_maximum_top_k(configuration):
    schema = RecommendationRequest.model_json_schema()

    expected = schema["properties"]["top_k"]["maximum"]

    assert configuration.max_top_k == expected
    assert configuration.max_top_k == 100


def test_default_candidate_k(configuration):
    expected = HybridSearchRequest.model_fields["candidate_k"].default

    assert configuration.default_candidate_k == expected
    assert configuration.default_candidate_k == 20


def test_maximum_candidate_k(configuration):
    schema = HybridSearchRequest.model_json_schema()

    expected = schema["properties"]["candidate_k"]["maximum"]

    assert configuration.max_candidate_k == expected
    assert configuration.max_candidate_k == 100


def test_default_rrf_k(configuration):
    expected = HybridSearchRequest.model_fields["rrf_k"].default

    assert configuration.default_rrf_k == expected
    assert configuration.default_rrf_k == 60


def test_default_context_mode(configuration):
    expected = RecommendationRequest.model_fields["context_matching_mode"].default

    assert configuration.default_context_matching_mode == expected

    assert configuration.default_context_matching_mode == "exact"


def test_default_missing_prediction_policy(configuration):
    expected = RecommendationRequest.model_fields["missing_prediction_policy"].default

    assert configuration.default_missing_prediction_policy == expected

    assert configuration.default_missing_prediction_policy == "retrieval_only"


def test_default_aesthetic_model(configuration):
    expected = RecommendationRequest.model_fields["aesthetic_model_name"].default

    assert configuration.default_aesthetic_model_name == expected

    assert configuration.default_aesthetic_model_name == "scene-aware-vit"


def test_online_aesthetic_inference_disabled(
    configuration,
):
    assert configuration.online_aesthetic_inference is False


def test_uploaded_image_recommendation_disabled(
    configuration,
):
    assert configuration.uploaded_image_recommendation is False


def test_supported_ranking_capabilities(configuration):
    assert configuration.metadata_filtering_supported is True

    assert configuration.ranking_explanations_supported is True


def test_configuration_serialization(configuration):
    serialized = configuration.model_dump_json()

    restored = RecommendationConfigResponse.model_validate_json(serialized)

    assert restored == configuration


def test_configuration_instances_are_independent():
    first = get_recommendation_configuration()

    first.supported_scenes.clear()

    second = get_recommendation_configuration()

    assert len(second.supported_scenes) == 10

    assert first is not second


def test_default_retrieval_top_k(configuration):
    expected = HybridSearchRequest.model_fields["top_k"].default

    assert configuration.default_retrieval_top_k == expected
    assert configuration.default_retrieval_top_k == 5


def test_maximum_retrieval_top_k(configuration):
    schema = HybridSearchRequest.model_json_schema()

    expected = schema["properties"]["top_k"]["maximum"]

    assert configuration.max_retrieval_top_k == expected
    assert configuration.max_retrieval_top_k == 100


def test_recommended_retrieval_top_k(configuration):
    assert configuration.recommended_retrieval_top_k == 20

    assert (
        configuration.recommended_retrieval_top_k <= configuration.max_retrieval_top_k
    )


def test_default_candidate_pool_consistency(configuration):
    assert (
        configuration.default_top_k
        <= configuration.default_retrieval_top_k
        <= configuration.default_candidate_k
    )


def test_recommended_pool_supports_reranking(configuration):
    assert (
        configuration.default_top_k
        < configuration.recommended_retrieval_top_k
        <= configuration.default_candidate_k
    )
