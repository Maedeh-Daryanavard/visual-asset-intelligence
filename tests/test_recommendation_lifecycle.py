"""Integration tests for recommendation application lifecycle."""

from unittest.mock import patch

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")
pytest.importorskip("qdrant_client")
pytest.importorskip("numpy")

from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from visual_asset_intelligence.database.vector_store_manager import (  # noqa: E402, E501
    VectorStoreManager,
)
from visual_asset_intelligence.main import app  # noqa: E402
from visual_asset_intelligence.recommendation.engine import (  # noqa: E402
    RecommendationEngine,
)
from visual_asset_intelligence.services import (  # noqa: E402
    clip_runtime,
)

MANAGER_PATH = (
    "visual_asset_intelligence.database.vector_store_manager.VectorStoreManager"
)


@pytest.fixture
def lifecycle_setup():
    """Run the real application with isolated vector storage."""

    vector_client = QdrantClient(":memory:")

    manager = VectorStoreManager(
        client=vector_client,
    )

    try:
        with (
            patch(
                MANAGER_PATH,
                return_value=manager,
            ) as manager_factory,
            patch.object(
                manager,
                "close",
                wraps=manager.close,
            ) as close_mock,
            patch.object(
                clip_runtime,
                "get_clip_embedder",
                side_effect=AssertionError(
                    "CLIP must not load during lifecycle tests."
                ),
            ) as clip_loader,
        ):
            yield {
                "manager": manager,
                "manager_factory": manager_factory,
                "close_mock": close_mock,
                "clip_loader": clip_loader,
            }

    finally:
        vector_client.close()


def test_vector_manager_initialized(lifecycle_setup):
    with TestClient(app):
        assert app.state.vector_store_manager is lifecycle_setup["manager"]

        lifecycle_setup["manager_factory"].assert_called_once()


def test_recommendation_engine_initialized(
    lifecycle_setup,
):
    with TestClient(app):
        engine = app.state.recommendation_engine

        assert isinstance(
            engine,
            RecommendationEngine,
        )


def test_shared_dinov2_store(lifecycle_setup):
    manager = lifecycle_setup["manager"]

    with TestClient(app):
        assert app.state.vector_store is manager.dinov2_store


def test_shared_clip_store(lifecycle_setup):
    manager = lifecycle_setup["manager"]

    with TestClient(app):
        assert app.state.clip_store is manager.clip_store


def test_recommendation_uses_shared_manager(
    lifecycle_setup,
):
    manager = lifecycle_setup["manager"]

    with TestClient(app):
        engine = app.state.recommendation_engine

        assert engine.hybrid_engine.manager is manager


def test_recommendation_engine_reused(
    lifecycle_setup,
):
    with TestClient(app) as client:
        initial_engine = app.state.recommendation_engine

        for _ in range(5):
            response = client.get("/health")

            assert response.status_code == 200

            assert app.state.recommendation_engine is initial_engine


def test_vector_manager_reused(lifecycle_setup):
    manager = lifecycle_setup["manager"]

    with TestClient(app) as client:
        for _ in range(5):
            response = client.get("/health")

            assert response.status_code == 200

            assert app.state.vector_store_manager is manager

        lifecycle_setup["manager_factory"].assert_called_once()


def test_startup_does_not_load_clip(
    lifecycle_setup,
):
    with TestClient(app):
        lifecycle_setup["clip_loader"].assert_not_called()


def test_configuration_does_not_load_clip(
    lifecycle_setup,
):
    with TestClient(app) as client:
        response = client.get("/recommendation/config")

        assert response.status_code == 200

        lifecycle_setup["clip_loader"].assert_not_called()


def test_vector_manager_closed_on_shutdown(
    lifecycle_setup,
):
    close_mock = lifecycle_setup["close_mock"]

    with TestClient(app):
        close_mock.assert_not_called()

    close_mock.assert_called_once_with()


def test_application_state_cleared_on_shutdown(
    lifecycle_setup,
):
    with TestClient(app):
        assert app.state.recommendation_engine is not None

        assert app.state.vector_store_manager is not None

    assert app.state.recommendation_engine is None
    assert app.state.vector_store_manager is None
    assert app.state.vector_store is None
    assert app.state.clip_store is None


def test_application_can_restart():
    first_client = QdrantClient(":memory:")
    second_client = QdrantClient(":memory:")

    try:
        first_manager = VectorStoreManager(
            client=first_client,
        )

        second_manager = VectorStoreManager(
            client=second_client,
        )

        with patch(
            MANAGER_PATH,
            side_effect=[
                first_manager,
                second_manager,
            ],
        ) as manager_factory:
            with TestClient(app) as client:
                assert client.get("/health").status_code == 200

                first_engine = app.state.recommendation_engine

                assert app.state.vector_store_manager is first_manager

            assert app.state.recommendation_engine is None

            with TestClient(app) as client:
                assert client.get("/health").status_code == 200

                second_engine = app.state.recommendation_engine

                assert app.state.vector_store_manager is second_manager

                assert second_engine is not first_engine

            assert manager_factory.call_count == 2

            assert app.state.recommendation_engine is None

    finally:
        first_client.close()
        second_client.close()


def test_cleanup_after_context_exception(
    lifecycle_setup,
):
    with pytest.raises(
        RuntimeError,
        match="Synthetic lifecycle failure",
    ):
        with TestClient(app):
            assert app.state.recommendation_engine is not None

            raise RuntimeError("Synthetic lifecycle failure")

    lifecycle_setup["close_mock"].assert_called_once_with()

    assert app.state.recommendation_engine is None
    assert app.state.vector_store_manager is None
    assert app.state.vector_store is None
    assert app.state.clip_store is None
