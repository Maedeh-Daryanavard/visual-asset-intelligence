"""Tests for uploaded-image hybrid retrieval."""

from datetime import datetime, timezone

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from PIL import Image  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from visual_asset_intelligence.database.vector_store_manager import (  # noqa: E402
    VectorStoreManager,
)
from visual_asset_intelligence.ingestion.hashing import (  # noqa: E402
    calculate_sha256,
)
from visual_asset_intelligence.ingestion.validator import (  # noqa: E402
    ImageValidationError,
)
from visual_asset_intelligence.retrieval.hybrid_search import (  # noqa: E402
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.embedding import (  # noqa: E402
    EmbeddingMetadata,
)
from visual_asset_intelligence.schemas.hybrid_search import (  # noqa: E402
    HybridSearchRequest,
)
from visual_asset_intelligence.schemas.uploaded_hybrid_search import (  # noqa: E402
    UploadedHybridSearchRequest,
)


@pytest.fixture
def query_image(tmp_path):

    path = tmp_path / "external.png"

    image = Image.new(
        "RGB",
        (128, 128),
        color="green",
    )

    image.save(path)
    image.close()

    return path


@pytest.fixture
def manager():

    client = QdrantClient(":memory:")

    manager = VectorStoreManager(
        client=client,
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
                    extracted_at=datetime.now(
                        timezone.utc,
                    ),
                )
                for index in range(2)
            ]

            store.upsert_embeddings(
                vectors=vectors,
                metadata=metadata,
            )

        yield manager

    finally:
        manager.close()
        client.close()


@pytest.fixture
def mock_embeddings(monkeypatch):

    calls = {
        "visual": 0,
        "semantic": 0,
    }

    def mock_image_embedding(image):

        calls["visual"] += 1

        vector = np.zeros(
            384,
            dtype=np.float32,
        )

        vector[0] = 1.0

        return vector

    def mock_text_embedding(query):

        calls["semantic"] += 1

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

    return calls


def test_uploaded_visual_search(
    manager,
    query_image,
    mock_embeddings,
):

    engine = HybridSearchEngine(manager)

    response = engine.search_uploaded_image(
        query_image,
        UploadedHybridSearchRequest(),
    )

    assert response.query_source == "uploaded"
    assert response.count == 2
    assert response.visual_weight == 1.0
    assert response.semantic_weight == 0.0
    assert response.results[0].filename == "image_0.jpg"

    assert mock_embeddings["visual"] == 1
    assert mock_embeddings["semantic"] == 0


def test_uploaded_hybrid_search(
    manager,
    query_image,
    mock_embeddings,
):

    engine = HybridSearchEngine(manager)

    response = engine.search_uploaded_image(
        query_image,
        UploadedHybridSearchRequest(
            query="Mountain landscape",
        ),
    )

    assert response.count == 2
    assert response.visual_candidates == 2
    assert response.semantic_candidates == 2

    assert mock_embeddings["visual"] == 1
    assert mock_embeddings["semantic"] == 1


def test_uploaded_query_identity(
    manager,
    query_image,
    mock_embeddings,
):

    engine = HybridSearchEngine(manager)

    response = engine.search_uploaded_image(
        query_image,
        UploadedHybridSearchRequest(),
    )

    assert response.query_filename == query_image.name

    assert response.query_asset_id == calculate_sha256(
        query_image,
    )


def test_uploaded_image_not_indexed(
    manager,
    query_image,
    mock_embeddings,
):

    engine = HybridSearchEngine(manager)

    visual_before = manager.dinov2_store.count()
    semantic_before = manager.clip_store.count()

    engine.search_uploaded_image(
        query_image,
        UploadedHybridSearchRequest(
            query="Nature",
        ),
    )

    assert manager.dinov2_store.count() == visual_before
    assert manager.clip_store.count() == semantic_before


def test_uploaded_empty_metadata_filter(
    manager,
    query_image,
    mock_embeddings,
    monkeypatch,
):

    engine = HybridSearchEngine(manager)

    monkeypatch.setattr(
        engine,
        "_resolve_metadata_filters",
        lambda filters: ([], 1.0),
    )

    response = engine.search_uploaded_image(
        query_image,
        UploadedHybridSearchRequest(
            query="Nature",
            filters={
                "min_width": 100000,
            },
        ),
    )

    assert response.eligible_assets == 0
    assert response.count == 0

    assert response.image_encoding_latency_ms == 0.0

    assert mock_embeddings["visual"] == 0
    assert mock_embeddings["semantic"] == 0


def test_uploaded_partial_metadata_filter(
    manager,
    query_image,
    mock_embeddings,
    monkeypatch,
):

    engine = HybridSearchEngine(manager)

    allowed_asset_id = f"{2:064x}"

    monkeypatch.setattr(
        engine,
        "_resolve_metadata_filters",
        lambda filters: (
            [allowed_asset_id],
            1.0,
        ),
    )

    response = engine.search_uploaded_image(
        query_image,
        UploadedHybridSearchRequest(
            query="Nature",
            filters={
                "min_width": 100,
            },
        ),
    )

    assert response.count == 1
    assert response.eligible_assets == 1

    assert response.results[0].asset_id == allowed_asset_id


def test_invalid_uploaded_image(
    manager,
    tmp_path,
    mock_embeddings,
):

    path = tmp_path / "invalid.jpg"

    path.write_text(
        "This is not an image.",
        encoding="utf-8",
    )

    engine = HybridSearchEngine(manager)

    with pytest.raises(ImageValidationError):
        engine.search_uploaded_image(
            path,
            UploadedHybridSearchRequest(),
        )

    assert mock_embeddings["visual"] == 0


def test_uploaded_semantic_only(
    manager,
    query_image,
    mock_embeddings,
):

    engine = HybridSearchEngine(manager)

    response = engine.search_uploaded_image(
        query_image,
        UploadedHybridSearchRequest(
            query="Nature",
            visual_weight=0.0,
            semantic_weight=1.0,
        ),
    )

    assert response.visual_candidates == 0
    assert response.semantic_candidates == 2

    assert mock_embeddings["visual"] == 0
    assert mock_embeddings["semantic"] == 1


def test_indexed_search_regression(
    manager,
    mock_embeddings,
):

    engine = HybridSearchEngine(manager)

    response = engine.search(
        HybridSearchRequest(
            asset_id=f"{1:064x}",
        )
    )

    assert response.query_source == "indexed"
    assert response.count == 1
    assert response.results[0].filename == "image_1.jpg"

    assert mock_embeddings["visual"] == 0


def test_uploaded_latency_fields(
    manager,
    query_image,
    mock_embeddings,
):

    engine = HybridSearchEngine(manager)

    response = engine.search_uploaded_image(
        query_image,
        UploadedHybridSearchRequest(),
    )

    assert response.image_encoding_latency_ms >= 0
    assert response.visual_latency_ms >= 0
    assert response.total_latency_ms >= 0

    assert response.total_latency_ms >= response.image_encoding_latency_ms
