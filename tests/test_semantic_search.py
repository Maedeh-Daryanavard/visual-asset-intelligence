"""Tests for the semantic text-to-image retrieval engine."""

from datetime import datetime, timezone

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402

from visual_asset_intelligence.database.qdrant_store import (  # noqa: E402
    CLIP_MODEL,
)
from visual_asset_intelligence.database.vector_store_manager import (  # noqa: E402
    VectorStoreManager,
)
from visual_asset_intelligence.retrieval.semantic_search import (  # noqa: E402
    SemanticSearchEngine,
)
from visual_asset_intelligence.schemas.embedding import (  # noqa: E402
    EmbeddingMetadata,
)
from visual_asset_intelligence.schemas.semantic_search import (  # noqa: E402
    TextSearchRequest,
)


@pytest.fixture
def semantic_engine(monkeypatch):
    client = QdrantClient(":memory:")
    manager = VectorStoreManager(client=client)

    vectors = np.zeros((3, 512), dtype=np.float32)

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
            embedding_dim=512,
            normalized=True,
            vector_index=index,
            extracted_at=datetime.now(timezone.utc),
        )
        for index in range(3)
    ]

    manager.clip_store.upsert_embeddings(
        vectors=vectors,
        metadata=metadata,
    )

    query_vector = np.zeros(512, dtype=np.float32)
    query_vector[0] = 1.0

    monkeypatch.setattr(
        "visual_asset_intelligence.retrieval.semantic_search.embed_text_query",
        lambda query: query_vector,
    )

    engine = SemanticSearchEngine(
        store=manager.clip_store,
        lock=manager.lock,
    )

    yield engine

    manager.close()
    client.close()


def test_semantic_search_returns_results(semantic_engine):
    response = semantic_engine.search(
        TextSearchRequest(
            query="A mountain landscape",
            top_k=3,
        )
    )

    assert response.count == 3
    assert len(response.results) == 3


def test_semantic_search_ranking(semantic_engine):
    response = semantic_engine.search(
        TextSearchRequest(
            query="A landscape",
            top_k=3,
        )
    )

    assert response.results[0].filename == "image_0.jpg"
    assert response.results[1].filename == "image_1.jpg"
    assert response.results[2].filename == "image_2.jpg"


def test_semantic_search_top_k(semantic_engine):
    response = semantic_engine.search(
        TextSearchRequest(
            query="A landscape",
            top_k=2,
        )
    )

    assert response.count == 2


def test_semantic_search_threshold(semantic_engine):
    response = semantic_engine.search(
        TextSearchRequest(
            query="A landscape",
            top_k=3,
            score_threshold=0.9,
        )
    )

    assert response.count == 1
    assert response.results[0].filename == "image_0.jpg"


def test_semantic_search_model_name(semantic_engine):
    response = semantic_engine.search(TextSearchRequest(query="A landscape"))

    assert response.model_name == CLIP_MODEL

    assert all(result.model_name == CLIP_MODEL for result in response.results)


def test_semantic_search_query_preserved(semantic_engine):
    response = semantic_engine.search(TextSearchRequest(query="A modern building"))

    assert response.query == "A modern building"


def test_semantic_search_latency(semantic_engine):
    response = semantic_engine.search(TextSearchRequest(query="A landscape"))

    assert response.encoding_latency_ms >= 0
    assert response.retrieval_latency_ms >= 0
    assert response.total_latency_ms >= 0

    assert response.total_latency_ms >= response.encoding_latency_ms


def test_semantic_search_empty_collection(semantic_engine):
    semantic_engine.store.client.delete(
        collection_name=semantic_engine.store.collection_name,
        points_selector=[
            str(point.id)
            for point in semantic_engine.store.client.scroll(
                collection_name=semantic_engine.store.collection_name,
                limit=100,
            )[0]
        ],
    )

    response = semantic_engine.search(TextSearchRequest(query="A landscape"))

    assert response.count == 0
    assert response.results == []
