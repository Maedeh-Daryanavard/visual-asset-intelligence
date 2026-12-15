"""Integration tests for semantic retrieval API endpoints."""

from datetime import datetime, timezone

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from visual_asset_intelligence.database.qdrant_store import (  # noqa: E402
    CLIP_MODEL,
)
from visual_asset_intelligence.database.vector_store_manager import (  # noqa: E402
    VectorStoreManager,
)
from visual_asset_intelligence.main import app  # noqa: E402
from visual_asset_intelligence.schemas.embedding import (  # noqa: E402
    EmbeddingMetadata,
)


@pytest.fixture
def api_client(monkeypatch):
    client = QdrantClient(":memory:")
    manager = VectorStoreManager(client=client)

    vectors = np.zeros((1, 512), dtype=np.float32)
    vectors[0, 0] = 1.0

    metadata = [
        EmbeddingMetadata(
            asset_id="a" * 64,
            filename="mountain.jpg",
            file_path="data/mountain.jpg",
            model_name=CLIP_MODEL,
            embedding_dim=512,
            normalized=True,
            vector_index=0,
            extracted_at=datetime.now(timezone.utc),
        )
    ]

    manager.clip_store.upsert_embeddings(
        vectors=vectors,
        metadata=metadata,
    )

    monkeypatch.setattr(
        app.state,
        "vector_store_manager",
        manager,
        raising=False,
    )

    monkeypatch.setattr(
        app.state,
        "vector_store",
        manager.dinov2_store,
        raising=False,
    )

    monkeypatch.setattr(
        app.state,
        "clip_store",
        manager.clip_store,
        raising=False,
    )

    monkeypatch.setattr(
        "visual_asset_intelligence.retrieval.semantic_search.embed_text_query",
        lambda query: vectors[0],
    )

    monkeypatch.setattr(
        "visual_asset_intelligence.api.semantic_retrieval.is_clip_loaded",
        lambda: False,
    )

    test_client = TestClient(app)

    yield test_client

    test_client.close()
    manager.close()
    client.close()


def test_semantic_stats(api_client):
    response = api_client.get("/retrieval/semantic-stats")

    assert response.status_code == 200

    data = response.json()

    assert data["embedding_dim"] == 512
    assert data["indexed_assets"] == 1
    assert data["model_name"] == CLIP_MODEL


def test_search_by_text(api_client):
    response = api_client.post(
        "/retrieval/search-by-text",
        json={
            "query": "A mountain landscape",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 1
    assert data["results"][0]["filename"] == "mountain.jpg"


def test_blank_query(api_client):
    response = api_client.post(
        "/retrieval/search-by-text",
        json={"query": "   "},
    )

    assert response.status_code == 422


def test_missing_query(api_client):
    response = api_client.post(
        "/retrieval/search-by-text",
        json={},
    )

    assert response.status_code == 422


def test_invalid_top_k(api_client):
    response = api_client.post(
        "/retrieval/search-by-text",
        json={
            "query": "A mountain",
            "top_k": 101,
        },
    )

    assert response.status_code == 422


def test_invalid_threshold(api_client):
    response = api_client.post(
        "/retrieval/search-by-text",
        json={
            "query": "A mountain",
            "score_threshold": 1.5,
        },
    )

    assert response.status_code == 422


def test_response_latency(api_client):
    response = api_client.post(
        "/retrieval/search-by-text",
        json={"query": "A mountain"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["encoding_latency_ms"] >= 0
    assert data["retrieval_latency_ms"] >= 0
    assert data["total_latency_ms"] >= 0


def test_database_unavailable(api_client):
    """Return HTTP 503 when the vector database is unavailable."""

    original_manager = app.state.vector_store_manager

    try:
        app.state.vector_store_manager = None

        response = api_client.post(
            "/retrieval/search-by-text",
            json={"query": "A mountain"},
        )

        assert response.status_code == 503

    finally:
        app.state.vector_store_manager = original_manager


def test_clip_dependencies_unavailable(
    api_client,
    monkeypatch,
):
    def unavailable_model(query):
        raise ImportError("CLIP unavailable")

    monkeypatch.setattr(
        "visual_asset_intelligence.retrieval.semantic_search.embed_text_query",
        unavailable_model,
    )

    response = api_client.post(
        "/retrieval/search-by-text",
        json={"query": "A mountain"},
    )

    assert response.status_code == 503


def test_model_resources_unavailable(
    api_client,
    monkeypatch,
):
    def unavailable_model(query):
        raise OSError("Model resources unavailable")

    monkeypatch.setattr(
        "visual_asset_intelligence.retrieval.semantic_search.embed_text_query",
        unavailable_model,
    )

    response = api_client.post(
        "/retrieval/search-by-text",
        json={"query": "A mountain"},
    )

    assert response.status_code == 503


def test_existing_visual_stats(api_client):
    response = api_client.get("/retrieval/stats")

    assert response.status_code == 200
    assert response.json()["embedding_dim"] == 384


def test_existing_health_endpoint(api_client):
    response = api_client.get("/health")

    assert response.status_code == 200


def test_semantic_search_uses_shared_lock(
    api_client,
    monkeypatch,
):
    from visual_asset_intelligence.api import semantic_retrieval

    manager = app.state.vector_store_manager

    original_engine = semantic_retrieval.SemanticSearchEngine

    captured = {}

    def recording_engine(*args, **kwargs):
        captured.update(kwargs)

        return original_engine(*args, **kwargs)

    monkeypatch.setattr(
        semantic_retrieval,
        "SemanticSearchEngine",
        recording_engine,
    )

    response = api_client.post(
        "/retrieval/search-by-text",
        json={
            "query": "A mountain landscape",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    assert captured["store"] is manager.clip_store

    assert captured["lock"] is manager.lock
