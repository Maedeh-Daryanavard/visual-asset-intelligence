"""API tests for hybrid retrieval endpoints."""

import io
import json
from datetime import datetime, timezone

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from visual_asset_intelligence.database.vector_store_manager import (  # noqa: E402
    VectorStoreManager,
)
from visual_asset_intelligence.main import app  # noqa: E402
from visual_asset_intelligence.retrieval.hybrid_search import (  # noqa: E402
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.embedding import (  # noqa: E402
    EmbeddingMetadata,
)


@pytest.fixture
def api_client(monkeypatch):

    qdrant_client = QdrantClient(":memory:")

    manager = VectorStoreManager(
        client=qdrant_client,
    )

    previous_manager = getattr(
        app.state,
        "vector_store_manager",
        None,
    )

    try:
        for store in (
            manager.dinov2_store,
            manager.clip_store,
        ):
            vectors = np.zeros(
                (2, store.vector_size),
                dtype=np.float32,
            )

            vectors[0, 0] = 1.0
            vectors[1, 1] = 1.0

            metadata = [
                EmbeddingMetadata(
                    asset_id=f"{index + 1:064x}",
                    filename=f"image_{index}.jpg",
                    file_path=f"data/image_{index}.jpg",
                    model_name=store.model_name,
                    embedding_dim=store.vector_size,
                    normalized=True,
                    vector_index=index,
                    extracted_at=datetime.now(timezone.utc),
                )
                for index in range(2)
            ]

            store.upsert_embeddings(
                vectors=vectors,
                metadata=metadata,
            )

        def mock_image_embedding(image):

            vector = np.zeros(
                384,
                dtype=np.float32,
            )

            vector[0] = 1.0

            return vector

        def mock_text_embedding(query):

            vector = np.zeros(
                512,
                dtype=np.float32,
            )

            vector[1] = 1.0

            return vector

        monkeypatch.setattr(
            "visual_asset_intelligence.services.embedding_service.embed_query_image",
            mock_image_embedding,
        )

        monkeypatch.setattr(
            "visual_asset_intelligence.retrieval.semantic_search.embed_text_query",
            mock_text_embedding,
        )

        app.state.vector_store_manager = manager

        client = TestClient(app)

        try:
            yield client
        finally:
            client.close()

    finally:
        app.state.vector_store_manager = previous_manager
        manager.close()
        qdrant_client.close()


@pytest.fixture
def image_bytes():

    buffer = io.BytesIO()

    with Image.new(
        "RGB",
        (128, 128),
        color="green",
    ) as image:
        image.save(buffer, format="PNG")

    return buffer.getvalue()


def test_hybrid_stats(api_client):

    response = api_client.get("/retrieval/hybrid-stats")

    assert response.status_code == 200

    data = response.json()

    assert data["fusion_method"] == "weighted_rrf"
    assert data["visual"]["embedding_dim"] == 384
    assert data["semantic"]["embedding_dim"] == 512
    assert data["visual"]["indexed_assets"] == 2


def test_text_only_search(api_client):

    response = api_client.post(
        "/retrieval/search-hybrid",
        json={"query": "Nature"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query_source"] == "text"
    assert data["visual_candidates"] == 0
    assert data["semantic_candidates"] == 2
    assert data["count"] == 2


def test_indexed_visual_search(api_client):

    response = api_client.post(
        "/retrieval/search-hybrid",
        json={"asset_id": f"{1:064x}"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query_source"] == "indexed"
    assert data["count"] == 1
    assert data["results"][0]["asset_id"] == f"{2:064x}"


def test_indexed_hybrid_search(api_client):

    response = api_client.post(
        "/retrieval/search-hybrid",
        json={
            "asset_id": f"{1:064x}",
            "query": "Nature",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["visual_candidates"] == 1
    assert data["semantic_candidates"] == 1
    assert data["count"] == 1


def test_missing_indexed_asset(api_client):

    response = api_client.post(
        "/retrieval/search-hybrid",
        json={"asset_id": "f" * 64},
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": "   "},
        {"query": "Nature", "top_k": 0},
        {
            "query": "Nature",
            "visual_weight": -0.5,
        },
        {
            "query": "Nature",
            "top_k": 10,
            "candidate_k": 5,
        },
        {
            "query": "Nature",
            "filters": {"min_width": 0},
        },
    ],
)
def test_invalid_hybrid_requests(api_client, payload):

    response = api_client.post(
        "/retrieval/search-hybrid",
        json=payload,
    )

    assert response.status_code == 422


def test_uploaded_visual_search(
    api_client,
    image_bytes,
):

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        files={
            "file": (
                "external.png",
                image_bytes,
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query_source"] == "uploaded"
    assert data["query_filename"] == "external.png"
    assert data["visual_candidates"] == 2
    assert data["semantic_candidates"] == 0


def test_uploaded_hybrid_search(
    api_client,
    image_bytes,
):

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        files={
            "file": (
                "external.png",
                image_bytes,
                "image/png",
            )
        },
        data={"query": "Nature"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["visual_candidates"] == 2
    assert data["semantic_candidates"] == 2


def test_uploaded_invalid_image(api_client):

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        files={
            "file": (
                "invalid.jpg",
                b"Not an image",
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 400


def test_unsupported_format(api_client):

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        files={
            "file": (
                "example.txt",
                b"Example",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_oversized_upload(
    api_client,
    image_bytes,
    monkeypatch,
):

    monkeypatch.setattr(
        "visual_asset_intelligence.api.hybrid_retrieval.MAX_FILE_SIZE",
        10,
    )

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        files={
            "file": (
                "external.png",
                image_bytes,
                "image/png",
            )
        },
    )

    assert response.status_code == 413


def test_invalid_filter_json(
    api_client,
    image_bytes,
):

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        files={
            "file": (
                "external.png",
                image_bytes,
                "image/png",
            )
        },
        data={"filters": "invalid-json"},
    )

    assert response.status_code == 422


def test_uploaded_partial_filter(
    api_client,
    image_bytes,
    monkeypatch,
):

    allowed_id = f"{2:064x}"

    monkeypatch.setattr(
        HybridSearchEngine,
        "_resolve_metadata_filters",
        lambda self, filters: ([allowed_id], 1.0),
    )

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        files={
            "file": (
                "external.png",
                image_bytes,
                "image/png",
            )
        },
        data={
            "query": "Nature",
            "filters": json.dumps({"min_width": 100}),
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["eligible_assets"] == 1
    assert data["count"] == 1
    assert data["results"][0]["asset_id"] == allowed_id


def test_empty_filter_results(
    api_client,
    image_bytes,
    monkeypatch,
):

    monkeypatch.setattr(
        HybridSearchEngine,
        "_resolve_metadata_filters",
        lambda self, filters: ([], 1.0),
    )

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        files={
            "file": (
                "external.png",
                image_bytes,
                "image/png",
            )
        },
        data={
            "query": "Nature",
            "filters": json.dumps({"min_width": 100000}),
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["eligible_assets"] == 0
    assert data["count"] == 0
    assert data["image_encoding_latency_ms"] == 0.0
    assert data["semantic_latency_ms"] == 0.0


def test_database_unavailable(api_client):

    previous_manager = app.state.vector_store_manager

    try:
        app.state.vector_store_manager = None

        response = api_client.get("/retrieval/hybrid-stats")

        assert response.status_code == 503

    finally:
        app.state.vector_store_manager = previous_manager


def test_uploaded_image_not_indexed(
    api_client,
    image_bytes,
):

    manager = app.state.vector_store_manager

    visual_before = manager.dinov2_store.count()
    semantic_before = manager.clip_store.count()

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        files={
            "file": (
                "external.png",
                image_bytes,
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    assert manager.dinov2_store.count() == visual_before
    assert manager.clip_store.count() == semantic_before


def test_missing_upload(api_client):

    response = api_client.post(
        "/retrieval/search-hybrid-by-image",
        data={"query": "Nature"},
    )

    assert response.status_code == 422


def test_health_regression(api_client):

    response = api_client.get("/health")

    assert response.status_code == 200
