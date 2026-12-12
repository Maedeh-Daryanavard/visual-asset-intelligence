"""Integration tests for CLIP vector storage."""

from datetime import datetime, timezone

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402

from visual_asset_intelligence.database.qdrant_store import (  # noqa: E402
    CLIP_COLLECTION,
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL,
    QdrantVectorStore,
)
from visual_asset_intelligence.schemas.embedding import (  # noqa: E402
    EmbeddingMetadata,
)


@pytest.fixture
def store():
    """Create an isolated in-memory CLIP collection."""

    client = QdrantClient(":memory:")

    vector_store = QdrantVectorStore(
        collection_name=CLIP_COLLECTION,
        vector_size=CLIP_EMBEDDING_DIM,
        model_name=CLIP_MODEL,
        client=client,
    )

    yield vector_store

    vector_store.close()


@pytest.fixture
def sample_data():
    """Create three normalized CLIP vectors."""

    vectors = np.zeros(
        (3, CLIP_EMBEDDING_DIM),
        dtype=np.float32,
    )

    vectors[0, 0] = 1.0

    vectors[1, 0] = 0.8
    vectors[1, 1] = 0.6

    vectors[2, 1] = 1.0

    metadata = [
        EmbeddingMetadata(
            asset_id=f"{index + 1:064x}",
            filename=f"image_{index}.jpg",
            file_path=f"data/image_{index}.jpg",
            model_name=CLIP_MODEL,
            embedding_dim=CLIP_EMBEDDING_DIM,
            normalized=True,
            vector_index=index,
            extracted_at=datetime.now(timezone.utc),
        )
        for index in range(3)
    ]

    return vectors, metadata


def test_clip_collection_name(store):
    assert store.collection_name == CLIP_COLLECTION


def test_empty_clip_collection(store):
    assert store.count() == 0


def test_clip_indexing(store, sample_data):
    vectors, metadata = sample_data

    processed = store.upsert_embeddings(vectors, metadata)

    assert processed == 3
    assert store.count() == 3


def test_clip_idempotency(store, sample_data):
    vectors, metadata = sample_data

    store.upsert_embeddings(vectors, metadata)
    store.upsert_embeddings(vectors, metadata)

    assert store.count() == 3


def test_clip_vector_retrieval(store, sample_data):
    vectors, metadata = sample_data

    store.upsert_embeddings(vectors, metadata)

    retrieved = store.get_vector(metadata[0].asset_id)

    assert len(retrieved) == 512

    assert np.allclose(
        retrieved,
        vectors[0],
        atol=1e-4,
    )


def test_reject_dinov2_dimensions(store, sample_data):
    _, metadata = sample_data

    wrong_vectors = np.zeros(
        (3, 384),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        store.upsert_embeddings(wrong_vectors, metadata)


def test_reject_wrong_model(store, sample_data):
    vectors, metadata = sample_data

    metadata[0] = metadata[0].model_copy(update={"model_name": "facebook/dinov2-small"})

    with pytest.raises(ValueError):
        store.upsert_embeddings(vectors, metadata)


def test_reject_non_normalized_vectors(store, sample_data):
    vectors, metadata = sample_data

    vectors[0] *= 2

    with pytest.raises(ValueError):
        store.upsert_embeddings(vectors, metadata)


def test_reject_non_finite_vectors(store, sample_data):
    vectors, metadata = sample_data

    vectors[0, 0] = np.nan

    with pytest.raises(ValueError):
        store.upsert_embeddings(vectors, metadata)


def test_clip_similarity_search(store, sample_data):
    vectors, metadata = sample_data

    store.upsert_embeddings(vectors, metadata)

    response = store.client.query_points(
        collection_name=CLIP_COLLECTION,
        query=vectors[0].tolist(),
        limit=3,
        with_payload=True,
    )

    results = response.points

    assert len(results) == 3

    assert results[0].payload["asset_id"] == metadata[0].asset_id

    assert results[1].payload["asset_id"] == metadata[1].asset_id

    assert results[0].score >= results[1].score


def test_independent_collections():
    client = QdrantClient(":memory:")

    try:
        QdrantVectorStore(client=client)

        QdrantVectorStore(
            collection_name=CLIP_COLLECTION,
            vector_size=CLIP_EMBEDDING_DIM,
            model_name=CLIP_MODEL,
            client=client,
        )

        names = {item.name for item in client.get_collections().collections}

        assert "visual_assets_dinov2" in names
        assert CLIP_COLLECTION in names

        dinov2_info = client.get_collection("visual_assets_dinov2")

        clip_info = client.get_collection(CLIP_COLLECTION)

        assert dinov2_info.config.params.vectors.size == 384

        assert clip_info.config.params.vectors.size == 512

    finally:
        client.close()
