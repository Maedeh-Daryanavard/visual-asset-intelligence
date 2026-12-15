"""Unit tests for the integrated recommendation engine."""

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")
pytest.importorskip("pydantic_settings")

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from visual_asset_intelligence.recommendation.engine import (
    RecommendationEngine,
)
from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchResponse,
    HybridSearchResult,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
    RecommendationWeights,
)

MODEL_NAME = "scene-aware-vit"
MODEL_VERSION = "test-model-v1"

ASSET_A = "a" * 64
ASSET_B = "b" * 64
ASSET_C = "c" * 64


def make_request(**overrides):
    """Create a valid recommendation request."""

    values = {
        "retrieval": {
            "query": "mountain landscape",
            "top_k": 3,
            "candidate_k": 3,
            "rrf_k": 60,
        },
        "top_k": 3,
        "target_scene": "landscape",
        "aesthetic_model_name": MODEL_NAME,
        "aesthetic_model_version": MODEL_VERSION,
        "missing_prediction_policy": "retrieval_only",
    }

    values.update(overrides)

    return RecommendationRequest(**values)


def make_prediction(
    asset_id,
    score,
    scene,
    confidence=0.9,
):
    """Create lightweight prediction metadata."""

    return SimpleNamespace(
        asset_id=asset_id,
        overall_score=score,
        scene_label=scene,
        scene_confidence=confidence,
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
    )


def make_retrieval_result(asset_id, filename, rank):
    """Create a deterministic semantic retrieval result."""

    fusion_score = 1.0 / (60 + rank)

    return HybridSearchResult(
        asset_id=asset_id,
        filename=filename,
        visual_rank=None,
        semantic_rank=rank,
        visual_score=None,
        semantic_score=0.9 - rank * 0.01,
        visual_contribution=0.0,
        semantic_contribution=fusion_score,
        fusion_score=fusion_score,
    )


def make_retrieval_response(results=None):
    """Create a simulated hybrid retrieval response."""

    if results is None:
        results = [
            make_retrieval_result(ASSET_A, "a.jpg", 1),
            make_retrieval_result(ASSET_B, "b.jpg", 2),
            make_retrieval_result(ASSET_C, "c.jpg", 3),
        ]

    return HybridSearchResponse(
        query_asset_id=None,
        query="mountain landscape",
        visual_weight=0.0,
        semantic_weight=1.0,
        rrf_k=60,
        visual_candidates=0,
        semantic_candidates=len(results),
        unique_candidates=len(results),
        count=len(results),
        results=results,
        visual_latency_ms=0.0,
        semantic_latency_ms=10.0,
        fusion_latency_ms=0.1,
        total_latency_ms=10.1,
        query_source="text",
    )


@pytest.fixture
def engine_setup():
    """Create an engine with mocked external dependencies."""

    hybrid_engine = MagicMock()

    hybrid_engine.search.return_value = make_retrieval_response()

    session_factory = MagicMock()

    session = session_factory.return_value.__enter__.return_value

    predictions = {
        ASSET_A: make_prediction(ASSET_A, 0.3, "architecture"),
        ASSET_B: make_prediction(ASSET_B, 0.9, "landscape", 0.8),
        ASSET_C: make_prediction(ASSET_C, 0.6, "landscape", 0.95),
    }

    with patch(
        "visual_asset_intelligence.recommendation.engine.AestheticRepository"
    ) as repository_class:
        repository = repository_class.return_value

        repository.get_latest_batch.return_value = predictions

        engine = RecommendationEngine(
            hybrid_engine,
            session_factory=session_factory,
        )

        yield SimpleNamespace(
            engine=engine,
            hybrid_engine=hybrid_engine,
            session_factory=session_factory,
            session=session,
            repository=repository,
            repository_class=repository_class,
            predictions=predictions,
        )


def test_complete_predictions(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    assert response.candidate_count == 3
    assert response.candidates_with_predictions == 3
    assert response.candidates_without_predictions == 0
    assert response.excluded_candidates == 0
    assert response.count == 3


def test_aesthetic_context_ranking(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    assert response.results[0].asset_id == ASSET_B

    assert response.results[1].asset_id == ASSET_C

    assert response.results[2].asset_id == ASSET_A


def test_retrieval_only_weights(engine_setup):
    request = make_request(
        weights=RecommendationWeights(
            retrieval=1.0,
            aesthetic=0.0,
            context=0.0,
        )
    )

    response = engine_setup.engine.recommend(request)

    assert [item.asset_id for item in response.results] == [ASSET_A, ASSET_B, ASSET_C]


def test_top_k_limit(engine_setup):
    response = engine_setup.engine.recommend(make_request(top_k=1))

    assert response.count == 1
    assert response.candidate_count == 3


def test_recommendation_ranks(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    assert [item.rank for item in response.results] == [1, 2, 3]


def test_original_retrieval_rank_preserved(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    first = response.results[0]

    assert first.asset_id == ASSET_B
    assert first.retrieval_rank == 2
    assert first.rank == 1


def test_batch_repository_called_once(engine_setup):
    engine_setup.engine.recommend(make_request())

    engine_setup.repository.get_latest_batch.assert_called_once_with(
        [ASSET_A, ASSET_B, ASSET_C],
        MODEL_NAME,
        MODEL_VERSION,
    )


def test_correct_session_injection(engine_setup):
    engine_setup.engine.recommend(make_request())

    engine_setup.repository_class.assert_called_once_with(engine_setup.session)


def test_hybrid_request_forwarded(engine_setup):
    request = make_request()

    engine_setup.engine.recommend(request)

    engine_setup.hybrid_engine.search.assert_called_once_with(request.retrieval)


def test_model_version_forwarded(engine_setup):
    request = make_request(aesthetic_model_version="another-version")

    engine_setup.repository.get_latest_batch.return_value = {}

    response = engine_setup.engine.recommend(request)

    engine_setup.repository.get_latest_batch.assert_called_once_with(
        [ASSET_A, ASSET_B, ASSET_C],
        MODEL_NAME,
        "another-version",
    )

    assert response.aesthetic_model_version == "another-version"
    assert response.candidates_with_predictions == 0


def test_prediction_provenance(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    for item in response.results:
        assert item.aesthetic_prediction_available
        assert item.aesthetic_model_name == MODEL_NAME
        assert item.aesthetic_model_version == MODEL_VERSION


def test_empty_retrieval_skips_database(engine_setup):
    engine_setup.hybrid_engine.search.return_value = make_retrieval_response([])

    response = engine_setup.engine.recommend(make_request())

    assert response.count == 0
    assert response.candidate_count == 0
    assert response.results == []

    engine_setup.session_factory.assert_not_called()

    engine_setup.repository.get_latest_batch.assert_not_called()


def test_missing_prediction_retrieval_fallback(engine_setup):
    del engine_setup.predictions[ASSET_B]

    response = engine_setup.engine.recommend(
        make_request(missing_prediction_policy="retrieval_only")
    )

    assert response.candidates_with_predictions == 2
    assert response.candidates_without_predictions == 1

    item = next(item for item in response.results if item.asset_id == ASSET_B)

    assert not item.aesthetic_prediction_available
    assert item.overall_aesthetic_score is None
    assert item.aesthetic_model_name is None
    assert item.aesthetic_model_version is None

    assert item.effective_weights.retrieval == 1.0
    assert item.effective_weights.aesthetic == 0.0
    assert item.effective_weights.context == 0.0

    assert item.recommendation_score == pytest.approx(item.components.retrieval)


def test_missing_prediction_explanation(engine_setup):
    del engine_setup.predictions[ASSET_B]

    response = engine_setup.engine.recommend(make_request())

    item = next(item for item in response.results if item.asset_id == ASSET_B)

    assert any("fell back to retrieval only" in reason for reason in item.explanation)


def test_missing_prediction_exclusion(engine_setup):
    del engine_setup.predictions[ASSET_B]

    response = engine_setup.engine.recommend(
        make_request(missing_prediction_policy="exclude")
    )

    assert response.excluded_candidates == 1
    assert response.count == 2

    assert ASSET_B not in [item.asset_id for item in response.results]


def test_missing_prediction_redistribution(engine_setup):
    engine_setup.predictions[ASSET_B].overall_score = None

    response = engine_setup.engine.recommend(
        make_request(missing_prediction_policy="redistribute")
    )

    item = next(item for item in response.results if item.asset_id == ASSET_B)

    assert item.effective_weights.retrieval == pytest.approx(0.8)

    assert item.effective_weights.aesthetic == 0.0

    assert item.effective_weights.context == pytest.approx(0.2)

    assert item.components.context == 1.0


def test_all_predictions_missing(engine_setup):
    engine_setup.predictions.clear()

    response = engine_setup.engine.recommend(make_request())

    assert response.candidates_with_predictions == 0
    assert response.candidates_without_predictions == 3
    assert response.count == 3

    assert [item.asset_id for item in response.results] == [ASSET_A, ASSET_B, ASSET_C]


def test_all_predictions_excluded(engine_setup):
    engine_setup.predictions.clear()

    response = engine_setup.engine.recommend(
        make_request(missing_prediction_policy="exclude")
    )

    assert response.excluded_candidates == 3
    assert response.count == 0
    assert response.results == []


def test_exact_context_matching(engine_setup):
    response = engine_setup.engine.recommend(
        make_request(context_matching_mode="exact")
    )

    results = {item.asset_id: item for item in response.results}

    assert results[ASSET_A].components.context == 0.0
    assert results[ASSET_B].components.context == 1.0
    assert results[ASSET_C].components.context == 1.0


def test_confidence_weighted_context(engine_setup):
    response = engine_setup.engine.recommend(
        make_request(context_matching_mode="confidence_weighted")
    )

    results = {item.asset_id: item for item in response.results}

    assert results[ASSET_A].components.context == 0.0

    assert results[ASSET_B].components.context == pytest.approx(0.8)

    assert results[ASSET_C].components.context == pytest.approx(0.95)


def test_no_target_scene(engine_setup):
    response = engine_setup.engine.recommend(make_request(target_scene=None))

    for item in response.results:
        assert item.components.context is None
        assert item.effective_weights.context == 0.0

        assert (
            item.effective_weights.retrieval + item.effective_weights.aesthetic
        ) == pytest.approx(1.0)


def test_context_dominant_ranking(engine_setup):
    response = engine_setup.engine.recommend(
        make_request(
            context_matching_mode="confidence_weighted",
            weights=RecommendationWeights(
                retrieval=0.05,
                aesthetic=0.05,
                context=0.9,
            ),
        )
    )

    assert response.results[0].asset_id == ASSET_C


def test_score_contribution_consistency(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    for item in response.results:
        total = (
            item.contributions.retrieval
            + item.contributions.aesthetic
            + item.contributions.context
        )

        assert total == pytest.approx(item.recommendation_score)


def test_effective_weights_sum_to_one(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    for item in response.results:
        total = (
            item.effective_weights.retrieval
            + item.effective_weights.aesthetic
            + item.effective_weights.context
        )

        assert total == pytest.approx(1.0)


def test_score_bounds(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    for item in response.results:
        assert 0.0 <= item.recommendation_score <= 1.0


def test_results_sorted_by_score(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    scores = [item.recommendation_score for item in response.results]

    assert scores == sorted(scores, reverse=True)


def test_explanations_available(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    for item in response.results:
        assert item.explanation

        assert any(
            "Largest score contribution" in reason for reason in item.explanation
        )


def test_latency_values(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    assert response.retrieval_latency_ms >= 0
    assert response.metadata_latency_ms >= 0
    assert response.reranking_latency_ms >= 0
    assert response.total_latency_ms >= 0

    component_total = (
        response.retrieval_latency_ms
        + response.metadata_latency_ms
        + response.reranking_latency_ms
    )

    assert response.total_latency_ms >= (component_total - 1e-6)


def test_deterministic_ranking(engine_setup):
    request = make_request()

    first = engine_setup.engine.recommend(request)

    second = engine_setup.engine.recommend(request)

    assert first.results == second.results


def test_json_serialization(engine_setup):
    response = engine_setup.engine.recommend(make_request())

    serialized = response.model_dump_json()

    restored = type(response).model_validate_json(serialized)

    assert restored == response


def test_database_error_propagates(engine_setup):
    engine_setup.repository.get_latest_batch.side_effect = RuntimeError(
        "Database unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Database unavailable",
    ):
        engine_setup.engine.recommend(make_request())


def test_retrieval_error_propagates(engine_setup):
    engine_setup.hybrid_engine.search.side_effect = RuntimeError(
        "Retrieval unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval unavailable",
    ):
        engine_setup.engine.recommend(make_request())

    engine_setup.session_factory.assert_not_called()


def test_raw_aesthetic_score_preserved(engine_setup):
    engine_setup.predictions[ASSET_B].overall_score = 1.2

    response = engine_setup.engine.recommend(make_request())

    item = next(item for item in response.results if item.asset_id == ASSET_B)

    assert item.overall_aesthetic_score == 1.2
    assert item.components.aesthetic == 1.0


def test_session_closed_after_recommendation(engine_setup):
    engine_setup.engine.recommend(make_request())

    engine_setup.session_factory.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize(
    "mode",
    ["exact", "confidence_weighted"],
)
def test_response_preserves_context_matching_mode(
    engine_setup,
    mode,
):
    request = make_request(context_matching_mode=mode)

    response = engine_setup.engine.recommend(request)

    assert response.context_matching_mode == mode
