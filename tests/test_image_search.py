"""Tests for uploaded image search and thumbnails."""

from datetime import datetime, timezone
from io import BytesIO

import pytest
from PIL import Image

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from visual_asset_intelligence.database.qdrant_store import (  # noqa: E402
    QdrantVectorStore,
)
from visual_asset_intelligence.main import app  # noqa: E402
from visual_asset_intelligence.schemas.embedding import (  # noqa: E402
    EmbeddingMetadata,
)


@pytest.fixture
def query_image():
    buffer = BytesIO()

    Image.new(
        "RGB",
        (64, 64),
        "blue",
    ).save(buffer, format="PNG")

    return buffer.getvalue()


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    directory = tmp_path / "data/raw/images"
    directory.mkdir(parents=True)

    image_path = directory / "sample.png"

    Image.new(
        "RGB",
        (64, 64),
        "blue",
    ).save(image_path)

    store = QdrantVectorStore(client=QdrantClient(":memory:"))

    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1.0

    metadata = EmbeddingMetadata(
        asset_id="a" * 64,
        filename="sample.png",
        file_path=str(image_path),
        model_name="facebook/dinov2-small",
        embedding_dim=384,
        normalized=True,
        vector_index=0,
        extracted_at=datetime.now(timezone.utc),
    )

    store.upsert_embeddings(
        vector.reshape(1, -1),
        [metadata],
    )

    monkeypatch.setattr(
        app.state,
        "vector_store",
        store,
        raising=False,
    )

    monkeypatch.setattr(
        "visual_asset_intelligence.api.retrieval.embed_query_image",
        lambda image: vector,
    )

    client = TestClient(app)

    try:
        yield client

    finally:
        client.close()
        store.close()


def test_search_uploaded_image(api_client, query_image):
    response = api_client.post(
        "/retrieval/search-by-image",
        files={
            "file": (
                "query.png",
                query_image,
                "image/png",
            )
        },
        data={"top_k": 5},
    )

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["query_asset_id"] is None


def test_corrupted_upload(api_client):
    response = api_client.post(
        "/retrieval/search-by-image",
        files={
            "file": (
                "invalid.jpg",
                b"invalid image",
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 400


def test_unsupported_upload(api_client):
    response = api_client.post(
        "/retrieval/search-by-image",
        files={
            "file": (
                "document.txt",
                b"not an image",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_invalid_top_k(api_client, query_image):
    response = api_client.post(
        "/retrieval/search-by-image",
        files={
            "file": (
                "query.png",
                query_image,
                "image/png",
            )
        },
        data={"top_k": 0},
    )

    assert response.status_code == 422


def test_thumbnail(api_client):
    response = api_client.get(f"/retrieval/thumbnail/{'a' * 64}")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"


def test_missing_thumbnail(api_client):
    response = api_client.get(f"/retrieval/thumbnail/{'f' * 64}")

    assert response.status_code == 404
