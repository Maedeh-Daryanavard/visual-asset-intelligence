"""Unit tests for the recommendation REST API."""

import logging
from copy import deepcopy
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")
pytest.importorskip("qdrant_client")
pytest.importorskip("numpy")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402

from visual_asset_intelligence.api.recommendation import (  # noqa: E402
    router,
)
from visual_asset_intelligence.core.exceptions import (  # noqa: E402
    AssetNotFoundError,
)
from visual_asset_intelligence.schemas.recommendation import (  # noqa: E402
    RecommendationRequest,
    RecommendationResponse,
)
from visual_asset_intelligence.schemas.recommendation_system import (  # noqa: E402, E501
    RecommendationConfigResponse,
    RecommendationStatsResponse,
)
from visual_asset_intelligence.services.recommendation_config import (  # noqa: E402, E501
    get_recommendation_configuration,
)

ENDPOINT = "/recommendation/recommend"

ASSET_A = "a" * 64
ASSET_B = "b" * 64
ASSET_C = "c" * 64

MODEL_NAME = "scene-aware-vit"
MODEL_VERSION = "test-model-v1"


@pytest.fixture
def payload():
    """Create a valid recommendation request."""

    return {
        "retrieval": {
            "query": "A beautiful mountain landscape",
            "top_k": 20,
            "candidate_k": 20,
        },
        "top_k": 5,
        "target_scene": "landscape",
        "context_matching_mode": "exact",
        "weights": {
            "retrieval": 0.6,
            "aesthetic": 0.25,
            "context": 0.15,
        },
        "aesthetic_model_name": MODEL_NAME,
        "aesthetic_model_version": MODEL_VERSION,
        "missing_prediction_policy": "retrieval_only",
    }


def make_result(
    asset_id=ASSET_A,
    filename="mountain.jpg",
    rank=1,
    retrieval_rank=2,
):
    """Create a controlled recommendation result."""

    return {
        "asset_id": asset_id,
        "filename": filename,
        "rank": rank,
        "retrieval_rank": retrieval_rank,
        "retrieval_fusion_score": 0.014,
        "aesthetic_prediction_available": True,
        "overall_aesthetic_score": 0.8,
        "scene_label": "landscape",
        "scene_confidence": 0.9,
        "aesthetic_model_name": MODEL_NAME,
        "aesthetic_model_version": MODEL_VERSION,
        "components": {
            "retrieval": 0.8,
            "aesthetic": 0.8,
            "context": 1.0,
        },
        "effective_weights": {
            "retrieval": 0.6,
            "aesthetic": 0.25,
            "context": 0.15,
        },
        "contributions": {
            "retrieval": 0.48,
            "aesthetic": 0.20,
            "context": 0.15,
        },
        "recommendation_score": 0.83,
        "explanation": [
            "The predicted scene matches the target scene.",
            "Largest score contribution: retrieval.",
        ],
    }


def make_response(
    request: RecommendationRequest,
    *,
    empty=False,
):
    """Create a schema-validated engine response."""

    results = [] if empty else [make_result()]
    count = len(results)

    return RecommendationResponse(
        query_asset_id=request.retrieval.asset_id,
        query=request.retrieval.query,
        target_scene=request.target_scene,
        context_matching_mode=request.context_matching_mode,
        requested_weights=request.weights,
        aesthetic_model_name=request.aesthetic_model_name,
        aesthetic_model_version=request.aesthetic_model_version,
        missing_prediction_policy=request.missing_prediction_policy,
        candidate_count=count,
        candidates_with_predictions=count,
        candidates_without_predictions=0,
        excluded_candidates=0,
        count=count,
        results=results,
        retrieval_latency_ms=10.0,
        metadata_latency_ms=2.0,
        reranking_latency_ms=0.5,
        total_latency_ms=13.0,
    )


@pytest.fixture
def api_setup():
    """Create an isolated API with a mocked engine."""

    app = FastAPI()
    app.include_router(router)

    engine = Mock()
    engine.recommend.side_effect = make_response

    app.state.recommendation_engine = engine

    with TestClient(app) as client:
        yield client, engine, app


def test_text_recommendation(api_setup, payload):
    client, engine, _ = api_setup

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == payload["retrieval"]["query"]
    assert data["query_asset_id"] is None
    assert data["count"] == 1

    engine.recommend.assert_called_once()


def test_indexed_image_recommendation(api_setup, payload):
    client, engine, _ = api_setup

    payload["retrieval"].pop("query")
    payload["retrieval"]["asset_id"] = ASSET_C

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["query_asset_id"] == ASSET_C
    assert data["query"] is None

    engine.recommend.assert_called_once()


def test_hybrid_recommendation(api_setup, payload):
    client, engine, _ = api_setup

    payload["retrieval"]["asset_id"] = ASSET_C

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["query_asset_id"] == ASSET_C
    assert data["query"] == payload["retrieval"]["query"]

    engine.recommend.assert_called_once()


def test_engine_receives_validated_request(api_setup, payload):
    client, engine, _ = api_setup

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    request = engine.recommend.call_args.args[0]

    assert isinstance(request, RecommendationRequest)

    assert request == RecommendationRequest.model_validate(payload)


def test_response_schema(api_setup, payload):
    client, _, _ = api_setup

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    result = RecommendationResponse.model_validate(response.json())

    assert result.count == 1
    assert len(result.results) == 1


def test_prediction_provenance(api_setup, payload):
    client, _, _ = api_setup

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    data = response.json()
    result = data["results"][0]

    assert data["aesthetic_model_name"] == MODEL_NAME
    assert data["aesthetic_model_version"] == MODEL_VERSION

    assert result["aesthetic_model_name"] == MODEL_NAME
    assert result["aesthetic_model_version"] == MODEL_VERSION

    assert result["aesthetic_prediction_available"] is True


@pytest.mark.parametrize(
    "mode",
    ["exact", "confidence_weighted"],
)
def test_context_mode_propagation(api_setup, payload, mode):
    client, engine, _ = api_setup

    payload["context_matching_mode"] = mode

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    assert response.json()["context_matching_mode"] == mode

    request = engine.recommend.call_args.args[0]

    assert request.context_matching_mode == mode


@pytest.mark.parametrize(
    "policy",
    ["retrieval_only", "redistribute", "exclude"],
)
def test_missing_policy_propagation(
    api_setup,
    payload,
    policy,
):
    client, engine, _ = api_setup

    payload["missing_prediction_policy"] = policy

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    assert response.json()["missing_prediction_policy"] == policy

    request = engine.recommend.call_args.args[0]

    assert request.missing_prediction_policy == policy


def test_metadata_filters_forwarded(api_setup, payload):
    client, engine, _ = api_setup

    payload["retrieval"]["filters"] = {
        "image_format": "JPEG",
        "orientation": "square",
        "min_width": 256,
    }

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    request = engine.recommend.call_args.args[0]

    assert request.retrieval.filters is not None
    assert request.retrieval.filters.image_format == "JPEG"
    assert request.retrieval.filters.orientation == "square"
    assert request.retrieval.filters.min_width == 256


def test_custom_weights_forwarded(api_setup, payload):
    client, engine, _ = api_setup

    payload["weights"] = {
        "retrieval": 0.2,
        "aesthetic": 0.5,
        "context": 0.3,
    }

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    request = engine.recommend.call_args.args[0]

    assert request.weights.retrieval == 0.2
    assert request.weights.aesthetic == 0.5
    assert request.weights.context == 0.3


def test_ranking_explanation_serialization(api_setup, payload):
    client, _, _ = api_setup

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    result = response.json()["results"][0]

    assert result["explanation"]
    assert result["rank"] == 1
    assert result["retrieval_rank"] == 2

    assert sum(result["contributions"].values()) == pytest.approx(
        result["recommendation_score"]
    )


def test_empty_recommendation_response(api_setup, payload):
    client, engine, _ = api_setup

    engine.recommend.side_effect = lambda request: make_response(request, empty=True)

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 0
    assert data["candidate_count"] == 0
    assert data["results"] == []


def test_latency_serialization(api_setup, payload):
    client, _, _ = api_setup

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["retrieval_latency_ms"] == 10.0
    assert data["metadata_latency_ms"] == 2.0
    assert data["reranking_latency_ms"] == 0.5
    assert data["total_latency_ms"] == 13.0


def test_repeated_requests(api_setup, payload):
    client, engine, _ = api_setup

    first = client.post(ENDPOINT, json=payload)
    second = client.post(ENDPOINT, json=payload)

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json() == second.json()

    assert engine.recommend.call_count == 2


def test_independent_requests(api_setup, payload):
    client, engine, _ = api_setup

    second_payload = deepcopy(payload)

    second_payload["target_scene"] = "architecture"

    first = client.post(ENDPOINT, json=payload)
    second = client.post(ENDPOINT, json=second_payload)

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["target_scene"] == "landscape"
    assert second.json()["target_scene"] == "architecture"

    assert engine.recommend.call_count == 2


@pytest.mark.parametrize(
    "field_path",
    [
        ("retrieval",),
        ("aesthetic_model_version",),
        ("retrieval", "query"),
    ],
)
def test_missing_required_fields(
    api_setup,
    payload,
    field_path,
):
    client, engine, _ = api_setup

    target = payload

    for key in field_path[:-1]:
        target = target[key]

    target.pop(field_path[-1])

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422
    assert response.json()["detail"]

    engine.recommend.assert_not_called()


@pytest.mark.parametrize(
    "version",
    ["", "   "],
)
def test_empty_model_version(
    api_setup,
    payload,
    version,
):
    client, engine, _ = api_setup

    payload["aesthetic_model_version"] = version

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422

    engine.recommend.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("query", ""),
        ("query", "   "),
        ("query", "a" * 1001),
        ("asset_id", "invalid-asset-id"),
        ("asset_id", "z" * 64),
    ],
)
def test_invalid_query_fields(
    api_setup,
    payload,
    field,
    value,
):
    client, engine, _ = api_setup

    payload["retrieval"][field] = value

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422

    engine.recommend.assert_not_called()


@pytest.mark.parametrize(
    "field_path,value",
    [
        (("top_k",), 0),
        (("top_k",), 101),
        (("top_k",), 21),
        (("retrieval", "top_k"), 0),
        (("retrieval", "candidate_k"), 101),
        (("retrieval", "candidate_k"), 10),
        (("retrieval", "rrf_k"), 0),
    ],
)
def test_invalid_ranking_limits(
    api_setup,
    payload,
    field_path,
    value,
):
    client, engine, _ = api_setup

    target = payload

    for key in field_path[:-1]:
        target = target[key]

    target[field_path[-1]] = value

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422

    engine.recommend.assert_not_called()


@pytest.mark.parametrize(
    "weights",
    [
        {
            "retrieval": -0.1,
            "aesthetic": 0.5,
            "context": 0.5,
        },
        {
            "retrieval": 1.1,
            "aesthetic": 0.0,
            "context": 0.0,
        },
        {
            "retrieval": 0.0,
            "aesthetic": 0.0,
            "context": 0.0,
        },
        {
            "retrieval": 0.5,
            "aesthetic": -0.1,
            "context": 0.5,
        },
        {
            "retrieval": 0.5,
            "aesthetic": 0.5,
            "context": 1.5,
        },
    ],
)
def test_invalid_recommendation_weights(
    api_setup,
    payload,
    weights,
):
    client, engine, _ = api_setup

    payload["weights"] = weights

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422

    engine.recommend.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_scene", "invalid-scene"),
        ("context_matching_mode", "unsupported"),
        ("missing_prediction_policy", "ignore"),
    ],
)
def test_invalid_recommendation_options(
    api_setup,
    payload,
    field,
    value,
):
    client, engine, _ = api_setup

    payload[field] = value

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422

    engine.recommend.assert_not_called()


@pytest.mark.parametrize(
    "filters",
    [
        {"min_width": -1},
        {"min_width": 512, "max_width": 256},
        {"image_format": "INVALID"},
        {"orientation": "diagonal"},
        {"max_file_size_bytes": -100},
    ],
)
def test_invalid_metadata_filters(
    api_setup,
    payload,
    filters,
):
    client, engine, _ = api_setup

    payload["retrieval"]["filters"] = filters

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422

    engine.recommend.assert_not_called()


@pytest.mark.parametrize(
    "body",
    [
        {},
        [],
        "invalid-request",
    ],
)
def test_invalid_request_body(
    api_setup,
    body,
):
    client, engine, _ = api_setup

    response = client.post(ENDPOINT, json=body)

    assert response.status_code == 422

    engine.recommend.assert_not_called()


def test_malformed_json(api_setup):
    client, engine, _ = api_setup

    response = client.post(
        ENDPOINT,
        content='{"retrieval":',
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422

    engine.recommend.assert_not_called()


def test_minimum_top_k(api_setup, payload):
    client, engine, _ = api_setup

    payload["top_k"] = 1

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    request = engine.recommend.call_args.args[0]

    assert request.top_k == 1


def test_maximum_top_k(api_setup, payload):
    client, engine, _ = api_setup

    payload["top_k"] = 100
    payload["retrieval"]["top_k"] = 100
    payload["retrieval"]["candidate_k"] = 100

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    request = engine.recommend.call_args.args[0]

    assert request.top_k == 100
    assert request.retrieval.top_k == 100
    assert request.retrieval.candidate_k == 100


def test_maximum_query_length(api_setup, payload):
    client, engine, _ = api_setup

    payload["retrieval"]["query"] = "a" * 1000

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    request = engine.recommend.call_args.args[0]

    assert len(request.retrieval.query) == 1000


def test_optional_target_scene(api_setup, payload):
    client, engine, _ = api_setup

    payload["target_scene"] = None

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    request = engine.recommend.call_args.args[0]

    assert request.target_scene is None


def test_valid_non_normalized_weights(
    api_setup,
    payload,
):
    client, engine, _ = api_setup

    payload["weights"] = {
        "retrieval": 0.8,
        "aesthetic": 0.8,
        "context": 0.4,
    }

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    request = engine.recommend.call_args.args[0]

    assert (
        request.weights.retrieval + request.weights.aesthetic + request.weights.context
    ) == pytest.approx(2.0)


def test_recommendation_engine_unavailable(
    api_setup,
    payload,
):
    client, engine, app = api_setup

    app.state.recommendation_engine = None

    response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert response.status_code == 503

    assert response.json()["detail"] == ("Recommendation engine is unavailable.")

    engine.recommend.assert_not_called()


def test_recommendation_engine_not_initialized(
    api_setup,
    payload,
):
    client, engine, app = api_setup

    del app.state.recommendation_engine

    response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert response.status_code == 503

    assert response.json()["detail"] == ("Recommendation engine is unavailable.")

    engine.recommend.assert_not_called()


def test_unknown_indexed_asset_error(
    api_setup,
    payload,
):
    client, engine, _ = api_setup

    unknown_asset_id = "0" * 64

    payload["retrieval"].pop("query")

    payload["retrieval"]["asset_id"] = unknown_asset_id

    engine.recommend.side_effect = AssetNotFoundError(unknown_asset_id)

    response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert response.status_code == 404

    assert response.json()["detail"] == ("Indexed query asset was not found.")

    engine.recommend.assert_called_once()


@pytest.mark.parametrize(
    "error,expected_detail",
    [
        (
            OperationalError(
                "SELECT private_table",
                {},
                RuntimeError("private-database-information"),
            ),
            "Metadata database is unavailable.",
        ),
        (
            ImportError("private-dependency-information"),
            "Required recommendation dependencies are unavailable.",
        ),
        (
            FileNotFoundError("private-model-checkpoint-path"),
            "A recommendation resource could not be loaded.",
        ),
        (
            PermissionError("private-resource-permission"),
            "A recommendation resource could not be loaded.",
        ),
    ],
)
def test_resource_unavailable_errors(
    api_setup,
    payload,
    error,
    expected_detail,
):
    client, engine, _ = api_setup

    engine.recommend.side_effect = error

    response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert response.status_code == 503

    assert response.json() == {
        "detail": expected_detail,
    }

    assert "private-" not in response.text

    engine.recommend.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("private-runtime-information"),
        KeyError("private-internal-key"),
        ValueError("private-internal-value"),
    ],
)
def test_unexpected_internal_errors(
    api_setup,
    payload,
    error,
):
    client, engine, _ = api_setup

    engine.recommend.side_effect = error

    response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert response.status_code == 500

    assert response.json() == {
        "detail": ("An unexpected recommendation error occurred."),
    }

    assert "private-" not in response.text

    engine.recommend.assert_called_once()


def test_unexpected_error_is_logged(
    api_setup,
    payload,
    caplog,
):
    client, engine, _ = api_setup

    engine.recommend.side_effect = RuntimeError("synthetic-internal-error")

    with caplog.at_level(logging.ERROR):
        response = client.post(
            ENDPOINT,
            json=payload,
        )

    assert response.status_code == 500

    assert "synthetic-internal-error" not in response.text

    error_records = [
        record
        for record in caplog.records
        if record.levelno >= logging.ERROR
        and record.name.startswith("visual_asset_intelligence")
    ]

    assert error_records

    assert any(
        record.exc_info is not None
        and isinstance(
            record.exc_info[1],
            RuntimeError,
        )
        for record in error_records
    )


def test_recovery_after_failed_request(
    api_setup,
    payload,
):
    client, engine, _ = api_setup

    engine.recommend.side_effect = RuntimeError("temporary-engine-failure")

    failed_response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert failed_response.status_code == 500

    engine.recommend.side_effect = make_response

    recovered_response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert recovered_response.status_code == 200

    assert recovered_response.json()["count"] == 1

    assert engine.recommend.call_count == 2


def test_validation_precedes_engine_availability(
    api_setup,
    payload,
):
    client, engine, app = api_setup

    app.state.recommendation_engine = None

    payload["top_k"] = 0

    response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert response.status_code == 422

    engine.recommend.assert_not_called()


STATS_ENDPOINT = "/recommendation/stats"

STATS_SERVICE_PATH = (
    "visual_asset_intelligence.api.recommendation.get_recommendation_statistics"
)


@pytest.fixture
def stats_response():
    """Create a valid statistics response."""

    return RecommendationStatsResponse(
        total_assets=100,
        dinov2_vectors=100,
        clip_vectors=95,
        aesthetic_predictions=120,
        predicted_assets=80,
        attribute_predictions=1320,
        aesthetic_coverage_percent=80.0,
        clip_loaded=False,
        available_aesthetic_models=[
            {
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "predicted_assets": 80,
                "prediction_count": 120,
                "coverage_percent": 80.0,
            },
        ],
    )


def test_statistics_endpoint_success(
    api_setup,
    stats_response,
):
    client, engine, _ = api_setup

    with patch(
        STATS_SERVICE_PATH,
        return_value=stats_response,
    ) as service:
        response = client.get(STATS_ENDPOINT)

    assert response.status_code == 200

    assert response.json() == stats_response.model_dump(mode="json")

    service.assert_called_once_with(engine.hybrid_engine.manager)

    engine.recommend.assert_not_called()


def test_statistics_response_schema(
    api_setup,
    stats_response,
):
    client, _, _ = api_setup

    with patch(
        STATS_SERVICE_PATH,
        return_value=stats_response,
    ):
        response = client.get(STATS_ENDPOINT)

    assert response.status_code == 200

    result = RecommendationStatsResponse.model_validate(response.json())

    assert result == stats_response


def test_statistics_engine_unavailable(api_setup):
    client, engine, app = api_setup

    app.state.recommendation_engine = None

    with patch(STATS_SERVICE_PATH) as service:
        response = client.get(STATS_ENDPOINT)

    assert response.status_code == 503

    service.assert_not_called()
    engine.recommend.assert_not_called()


@pytest.mark.parametrize(
    "error,status_code",
    [
        (
            OperationalError(
                "SELECT private_table",
                {},
                RuntimeError("private-database-error"),
            ),
            503,
        ),
        (
            OSError("private-vector-store-path"),
            503,
        ),
        (
            RuntimeError("private-unexpected-error"),
            500,
        ),
    ],
)
def test_statistics_error_handling(
    api_setup,
    error,
    status_code,
):
    client, _, _ = api_setup

    with patch(
        STATS_SERVICE_PATH,
        side_effect=error,
    ):
        response = client.get(STATS_ENDPOINT)

    assert response.status_code == status_code

    assert response.json()["detail"]

    assert "private-" not in response.text


def test_empty_statistics_endpoint(api_setup):
    client, _, _ = api_setup

    empty_statistics = RecommendationStatsResponse(
        total_assets=0,
        dinov2_vectors=0,
        clip_vectors=0,
        aesthetic_predictions=0,
        predicted_assets=0,
        attribute_predictions=0,
        aesthetic_coverage_percent=0.0,
        clip_loaded=False,
        available_aesthetic_models=[],
    )

    with patch(
        STATS_SERVICE_PATH,
        return_value=empty_statistics,
    ):
        response = client.get(STATS_ENDPOINT)

    assert response.status_code == 200

    data = response.json()

    assert data["total_assets"] == 0
    assert data["aesthetic_coverage_percent"] == 0.0
    assert data["available_aesthetic_models"] == []


def test_statistics_unexpected_error_logged(
    api_setup,
    caplog,
):
    client, _, _ = api_setup

    with (
        patch(
            STATS_SERVICE_PATH,
            side_effect=RuntimeError("synthetic-statistics-error"),
        ),
        caplog.at_level(logging.ERROR),
    ):
        response = client.get(STATS_ENDPOINT)

    assert response.status_code == 500

    assert "synthetic-statistics-error" not in response.text

    assert any(
        record.levelno >= logging.ERROR
        and record.exc_info is not None
        and isinstance(record.exc_info[1], RuntimeError)
        for record in caplog.records
    )


CONFIG_ENDPOINT = "/recommendation/config"


def test_configuration_endpoint_success(api_setup):
    client, engine, _ = api_setup

    response = client.get(CONFIG_ENDPOINT)

    assert response.status_code == 200

    expected = get_recommendation_configuration()

    assert response.json() == expected.model_dump(mode="json")

    engine.recommend.assert_not_called()


def test_configuration_response_schema(api_setup):
    client, _, _ = api_setup

    response = client.get(CONFIG_ENDPOINT)

    assert response.status_code == 200

    configuration = RecommendationConfigResponse.model_validate(response.json())

    assert configuration == get_recommendation_configuration()


def test_configuration_available_without_engine(
    api_setup,
):
    client, engine, app = api_setup

    app.state.recommendation_engine = None

    response = client.get(CONFIG_ENDPOINT)

    assert response.status_code == 200

    assert response.json()["default_top_k"] == 5

    engine.recommend.assert_not_called()


def test_configuration_available_without_engine_state(
    api_setup,
):
    client, engine, app = api_setup

    del app.state.recommendation_engine

    response = client.get(CONFIG_ENDPOINT)

    assert response.status_code == 200

    assert response.json()["default_top_k"] == 5

    engine.recommend.assert_not_called()


def test_configuration_does_not_access_runtime_resources(
    api_setup,
):
    client, engine, _ = api_setup

    with patch(STATS_SERVICE_PATH) as stats_service:
        response = client.get(CONFIG_ENDPOINT)

    assert response.status_code == 200

    stats_service.assert_not_called()

    assert engine.mock_calls == []


def test_configuration_retrieval_pool_parameters(api_setup):
    client, _, _ = api_setup

    response = client.get(CONFIG_ENDPOINT)

    assert response.status_code == 200

    data = response.json()

    assert data["default_top_k"] == 5
    assert data["default_candidate_k"] == 20
    assert data["default_retrieval_top_k"] == 5
    assert data["max_retrieval_top_k"] == 100
    assert data["recommended_retrieval_top_k"] == 20
