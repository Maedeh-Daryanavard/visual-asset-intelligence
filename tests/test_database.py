"""Integration tests for PostgreSQL and metadata synchronization."""

import os
from datetime import datetime, timezone

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")
pytest.importorskip("qdrant_client")

import numpy as np  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from sqlalchemy import func, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from visual_asset_intelligence.database.models import (  # noqa: E402
    Asset,
    EmbeddingRecord,
)
from visual_asset_intelligence.database.qdrant_store import (  # noqa: E402
    QdrantVectorStore,
)
from visual_asset_intelligence.database.repositories.asset_repository import (  # noqa: E402, E501
    AssetRepository,
)
from visual_asset_intelligence.database.session import get_engine  # noqa: E402
from visual_asset_intelligence.schemas.embedding import (  # noqa: E402
    EmbeddingMetadata,
)
from visual_asset_intelligence.schemas.image import ImageMetadata  # noqa: E402
from visual_asset_intelligence.services.metadata_sync import (  # noqa: E402
    synchronize_metadata,
)

pytestmark = pytest.mark.skipif(
    os.getenv("VAI_RUN_DB_TESTS") != "1",
    reason="PostgreSQL integration tests are disabled.",
)


@pytest.fixture
def session():
    """Run tests inside a rollback-only transaction."""

    engine = get_engine()

    if not engine.url.database.endswith("_test"):
        pytest.fail("A dedicated test database is required.")

    with engine.connect() as connection:
        transaction = connection.begin()

        db_session = Session(bind=connection)

        try:
            yield db_session

        finally:
            db_session.close()
            transaction.rollback()


@pytest.fixture
def sample_asset():
    return ImageMetadata(
        asset_id="b" * 64,
        filename="sample.jpg",
        file_path="data/raw/images/sample.jpg",
        file_size_bytes=1000,
        width=100,
        height=80,
        image_format="JPEG",
        color_mode="RGB",
        aspect_ratio=1.25,
        ingested_at=datetime.now(timezone.utc),
    )


def test_asset_upsert(session, sample_asset):
    repository = AssetRepository(session)

    repository.upsert(sample_asset)

    result = repository.get(sample_asset.asset_id)

    assert result is not None
    assert result.filename == "sample.jpg"
    assert result.width == 100


def test_duplicate_asset(session, sample_asset):
    repository = AssetRepository(session)

    before = repository.count()

    repository.upsert(sample_asset)
    repository.upsert(sample_asset)

    assert repository.count() == before + 1


def test_asset_update(session, sample_asset):
    repository = AssetRepository(session)

    repository.upsert(sample_asset)

    updated = sample_asset.model_copy(update={"filename": "updated.jpg"})

    repository.upsert(updated)

    session.expire_all()

    result = repository.get(sample_asset.asset_id)

    assert result.filename == "updated.jpg"


def test_metadata_synchronization(session, sample_asset):
    store = QdrantVectorStore(client=QdrantClient(":memory:"))

    vector = np.zeros((1, 384), dtype=np.float32)
    vector[0, 0] = 1.0

    metadata = EmbeddingMetadata(
        asset_id=sample_asset.asset_id,
        filename=sample_asset.filename,
        file_path=sample_asset.file_path,
        model_name="facebook/dinov2-small",
        embedding_dim=384,
        normalized=True,
        vector_index=0,
        extracted_at=datetime.now(timezone.utc),
    )

    try:
        store.upsert_embeddings(vector, [metadata])

        result = synchronize_metadata(
            session,
            store,
            [sample_asset],
        )

        synchronize_metadata(
            session,
            store,
            [sample_asset],
        )

        count = session.scalar(
            select(func.count())
            .select_from(EmbeddingRecord)
            .where(EmbeddingRecord.asset_id == sample_asset.asset_id)
        )

        assert result["registered_embeddings"] == 1
        assert result["missing_embeddings"] == 0
        assert count == 1

        assert (
            session.get(
                Asset,
                sample_asset.asset_id,
            )
            is not None
        )

    finally:
        store.close()


def test_missing_embedding(session, sample_asset):
    store = QdrantVectorStore(client=QdrantClient(":memory:"))

    try:
        result = synchronize_metadata(
            session,
            store,
            [sample_asset],
        )

        assert result["processed_assets"] == 1
        assert result["missing_embeddings"] == 1

    finally:
        store.close()
