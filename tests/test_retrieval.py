"""Tests for vector storage and visual retrieval."""

from datetime import datetime, timezone

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from visual_asset_intelligence.database.qdrant_store import (  # noqa: E402
    QdrantVectorStore,
    generate_point_id,
)
from visual_asset_intelligence.main import app  # noqa: E402
from visual_asset_intelligence.retrieval.visual_search import (  # noqa: E402
    VisualSearchEngine,
)
from visual_asset_intelligence.schemas.embedding import (  # noqa: E402
    EmbeddingMetadata,
)
from visual_asset_intelligence.schemas.retrieval import (  # noqa: E402
    SearchRequest,
)


@pytest.fixture
def sample_data():
    vectors = np.zeros(
        (3, 384),
        dtype=np.float32,
    )

    vectors[0, 0] = 1.0
    vectors[1, 0] = 0.8
    vectors[1, 1] = 0.6
    vectors[2, 1] = 1.0

    metadata = [
        EmbeddingMetadata(
            asset_id=f"{index:064x}",
            filename=f"image_{index}.jpg",
            file_path=f"data/image_{index}.jpg",
            model_name="facebook/dinov2-small",
            embedding_dim=384,
            normalized=True,
            vector_index=index,
            extracted_at=datetime.now(timezone.utc),
        )
        for index in range(3)
    ]

    return vectors, metadata


@pytest.fixture
def store():
    client = QdrantClient(":memory:")

    vector_store = QdrantVectorStore(client=client)

    yield vector_store

    vector_store.close()


@pytest.fixture
def indexed_store(store, sample_data):
    vectors, metadata = sample_data

    store.upsert_embeddings(
        vectors,
        metadata,
    )

    return store


def test_deterministic_point_id():
    asset_id = "a" * 64

    assert generate_point_id(asset_id) == generate_point_id(asset_id)


def test_empty_collection(store):
    assert store.count() == 0


def test_index_embeddings(indexed_store):
    assert indexed_store.count() == 3


def test_duplicate_upsert(indexed_store, sample_data):
    vectors, metadata = sample_data

    indexed_store.upsert_embeddings(
        vectors,
        metadata,
    )

    assert indexed_store.count() == 3


def test_invalid_vector_shape(store, sample_data):
    _, metadata = sample_data

    with pytest.raises(ValueError):
        store.upsert_embeddings(
            np.zeros((3, 10)),
            metadata,
        )


def test_retrieve_vector(indexed_store, sample_data):
    vectors, metadata = sample_data

    result = indexed_store.get_vector(metadata[0].asset_id)

    assert np.allclose(result, vectors[0])


def test_missing_asset(indexed_store):
    with pytest.raises(KeyError):
        indexed_store.get_vector("f" * 64)


def test_similarity_search(indexed_store, sample_data):
    _, metadata = sample_data

    engine = VisualSearchEngine(indexed_store)

    result = engine.search(
        SearchRequest(
            asset_id=metadata[0].asset_id,
            top_k=2,
        )
    )

    assert result.count == 2

    assert result.results[0].asset_id == metadata[1].asset_id

    assert result.results[0].score == pytest.approx(
        0.8,
        abs=1e-5,
    )


def test_include_self(indexed_store, sample_data):
    _, metadata = sample_data

    engine = VisualSearchEngine(indexed_store)

    result = engine.search(
        SearchRequest(
            asset_id=metadata[0].asset_id,
            top_k=1,
            exclude_self=False,
        )
    )

    assert result.results[0].asset_id == metadata[0].asset_id


def test_score_threshold(indexed_store, sample_data):
    _, metadata = sample_data

    engine = VisualSearchEngine(indexed_store)

    result = engine.search(
        SearchRequest(
            asset_id=metadata[0].asset_id,
            top_k=3,
            score_threshold=0.5,
        )
    )

    assert result.count == 1


def test_metadata_filter(indexed_store, sample_data):
    _, metadata = sample_data

    engine = VisualSearchEngine(indexed_store)

    result = engine.search(
        SearchRequest(
            asset_id=metadata[0].asset_id,
            model_name="unknown-model",
        )
    )

    assert result.count == 0


def test_stats_api(indexed_store, monkeypatch):
    monkeypatch.setattr(
        app.state,
        "vector_store",
        indexed_store,
        raising=False,
    )

    client = TestClient(app)

    response = client.get("/retrieval/stats")

    assert response.status_code == 200
    assert response.json()["indexed_assets"] == 3


def test_search_api(
    indexed_store,
    sample_data,
    monkeypatch,
):
    _, metadata = sample_data

    monkeypatch.setattr(
        app.state,
        "vector_store",
        indexed_store,
        raising=False,
    )

    client = TestClient(app)

    response = client.post(
        "/retrieval/search",
        json={
            "asset_id": metadata[0].asset_id,
            "top_k": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["count"] == 2


def test_missing_asset_api(
    indexed_store,
    monkeypatch,
):
    monkeypatch.setattr(
        app.state,
        "vector_store",
        indexed_store,
        raising=False,
    )

    client = TestClient(app)

    response = client.post(
        "/retrieval/search",
        json={
            "asset_id": "f" * 64,
            "top_k": 5,
        },
    )

    assert response.status_code == 404
