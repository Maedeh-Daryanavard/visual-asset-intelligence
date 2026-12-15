"""Unit tests for recommendation statistics service."""

from unittest.mock import MagicMock, Mock, patch

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")
pytest.importorskip("qdrant_client")
pytest.importorskip("numpy")

from visual_asset_intelligence.database.repositories import (  # noqa: E402
    recommendation_stats_repository as stats_repository,
)
from visual_asset_intelligence.services import (  # noqa: E402
    recommendation_stats,
)


@pytest.mark.parametrize(
    "predicted,total,expected",
    [
        (0, 0, 0.0),
        (0, 100, 0.0),
        (25, 100, 25.0),
        (50, 100, 50.0),
        (100, 100, 100.0),
        (1, 3, 100.0 / 3),
    ],
)
def test_calculate_coverage(
    predicted,
    total,
    expected,
):
    result = recommendation_stats.calculate_coverage(
        predicted,
        total,
    )

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "predicted,total",
    [
        (-1, 100),
        (0, -1),
        (101, 100),
        (1, 0),
    ],
)
def test_invalid_coverage_counts(predicted, total):
    with pytest.raises(ValueError):
        recommendation_stats.calculate_coverage(
            predicted,
            total,
        )


@pytest.fixture
def stats_setup():
    """Create isolated statistics dependencies."""

    manager = Mock()
    manager.lock = MagicMock()

    manager.dinov2_store.count.return_value = 100
    manager.clip_store.count.return_value = 95

    session = Mock()
    session_factory = MagicMock()

    session_factory.return_value.__enter__.return_value = session

    database_statistics = stats_repository.DatabaseRecommendationStatistics(
        total_assets=100,
        aesthetic_predictions=120,
        predicted_assets=80,
        attribute_predictions=1320,
        models=(
            stats_repository.ModelPredictionStatistics(
                model_name="scene-aware-vit",
                model_version="v1",
                predicted_assets=80,
                prediction_count=100,
            ),
            stats_repository.ModelPredictionStatistics(
                model_name="hybrid-ann-snn",
                model_version="v1",
                predicted_assets=20,
                prediction_count=20,
            ),
        ),
    )

    with (
        patch.object(
            stats_repository,
            "RecommendationStatsRepository",
        ) as repository_class,
        patch.object(
            recommendation_stats,
            "is_clip_loaded",
            return_value=False,
        ) as clip_loaded,
    ):
        repository = repository_class.return_value

        repository.get_statistics.return_value = database_statistics

        yield {
            "manager": manager,
            "session": session,
            "session_factory": session_factory,
            "repository": repository,
            "repository_class": repository_class,
            "clip_loaded": clip_loaded,
        }


def get_statistics(setup):
    return recommendation_stats.get_recommendation_statistics(
        setup["manager"],
        session_factory=setup["session_factory"],
    )


def test_global_statistics(stats_setup):
    result = get_statistics(stats_setup)

    assert result.status == "ready"
    assert result.total_assets == 100
    assert result.dinov2_vectors == 100
    assert result.clip_vectors == 95
    assert result.aesthetic_predictions == 120
    assert result.predicted_assets == 80
    assert result.attribute_predictions == 1320

    assert result.aesthetic_coverage_percent == (pytest.approx(80.0))


def test_model_specific_statistics(stats_setup):
    result = get_statistics(stats_setup)

    models = {model.model_name: model for model in result.available_aesthetic_models}

    assert len(models) == 2

    teacher = models["scene-aware-vit"]
    student = models["hybrid-ann-snn"]

    assert teacher.model_version == "v1"
    assert teacher.predicted_assets == 80
    assert teacher.prediction_count == 100
    assert teacher.coverage_percent == pytest.approx(80.0)

    assert student.model_version == "v1"
    assert student.predicted_assets == 20
    assert student.prediction_count == 20
    assert student.coverage_percent == pytest.approx(20.0)


@pytest.mark.parametrize(
    "loaded",
    [False, True],
)
def test_clip_loading_status(stats_setup, loaded):
    stats_setup["clip_loaded"].return_value = loaded

    result = get_statistics(stats_setup)

    assert result.clip_loaded is loaded

    stats_setup["clip_loaded"].assert_called_once()


def test_vector_counts_called_once(stats_setup):
    get_statistics(stats_setup)

    manager = stats_setup["manager"]

    manager.dinov2_store.count.assert_called_once_with()
    manager.clip_store.count.assert_called_once_with()


def test_vector_store_lock_used(stats_setup):
    get_statistics(stats_setup)

    lock = stats_setup["manager"].lock

    lock.__enter__.assert_called_once()
    lock.__exit__.assert_called_once()


def test_repository_receives_session(stats_setup):
    get_statistics(stats_setup)

    stats_setup["repository_class"].assert_called_once_with(stats_setup["session"])

    stats_setup["repository"].get_statistics.assert_called_once_with()


def test_database_session_closed(stats_setup):
    get_statistics(stats_setup)

    session_factory = stats_setup["session_factory"]

    session_factory.assert_called_once_with()

    session_factory.return_value.__exit__.assert_called_once()


def test_empty_system_statistics(stats_setup):
    manager = stats_setup["manager"]

    manager.dinov2_store.count.return_value = 0
    manager.clip_store.count.return_value = 0

    stats_setup[
        "repository"
    ].get_statistics.return_value = stats_repository.DatabaseRecommendationStatistics(
        total_assets=0,
        aesthetic_predictions=0,
        predicted_assets=0,
        attribute_predictions=0,
        models=(),
    )

    result = get_statistics(stats_setup)

    assert result.total_assets == 0
    assert result.dinov2_vectors == 0
    assert result.clip_vectors == 0
    assert result.aesthetic_predictions == 0
    assert result.predicted_assets == 0
    assert result.attribute_predictions == 0
    assert result.aesthetic_coverage_percent == 0.0
    assert result.available_aesthetic_models == []


def test_assets_without_predictions(stats_setup):
    stats_setup[
        "repository"
    ].get_statistics.return_value = stats_repository.DatabaseRecommendationStatistics(
        total_assets=100,
        aesthetic_predictions=0,
        predicted_assets=0,
        attribute_predictions=0,
        models=(),
    )

    result = get_statistics(stats_setup)

    assert result.total_assets == 100
    assert result.predicted_assets == 0
    assert result.aesthetic_coverage_percent == 0.0
    assert result.available_aesthetic_models == []


def test_database_error_propagates(stats_setup):
    stats_setup["repository"].get_statistics.side_effect = RuntimeError(
        "Synthetic database error"
    )

    with pytest.raises(
        RuntimeError,
        match="Synthetic database error",
    ):
        get_statistics(stats_setup)

    stats_setup["session_factory"].return_value.__exit__.assert_called_once()


def test_vector_store_error_propagates(stats_setup):
    manager = stats_setup["manager"]

    manager.dinov2_store.count.side_effect = OSError("Synthetic vector store error")

    with pytest.raises(
        OSError,
        match="Synthetic vector store error",
    ):
        get_statistics(stats_setup)

    manager.lock.__exit__.assert_called_once()

    stats_setup["session_factory"].assert_not_called()
