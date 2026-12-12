"""Database integration tests for multimodal embedding metadata."""

import os
from datetime import datetime, timezone

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")
pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402
from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from visual_asset_intelligence.database.models import (  # noqa: E402
    Asset,
    EmbeddingRecord,
)
from visual_asset_intelligence.database.session import (  # noqa: E402
    get_engine,
)
from visual_asset_intelligence.database.vector_store_manager import (  # noqa: E402
    VectorStoreManager,
)
from visual_asset_intelligence.schemas.embedding import (  # noqa: E402
    EmbeddingMetadata,
)
from visual_asset_intelligence.schemas.image import (  # noqa: E402
    ImageMetadata,
)
from visual_asset_intelligence.services.metadata_sync import (  # noqa: E402
    synchronize_metadata,
)

pytestmark = pytest.mark.skipif(
    os.getenv("VAI_RUN_DB_TESTS") != "1",
    reason="PostgreSQL integration tests disabled.",
)


@pytest.fixture
def db_session():
    engine = get_engine()

    assert engine.url.database.endswith("_test")

    with engine.connect() as connection:
        transaction = connection.begin()

        session = Session(bind=connection)

        try:
            yield session

        finally:
            session.close()

            if transaction.is_active:
                transaction.rollback()


@pytest.fixture
def multimodal_data():
    client = QdrantClient(":memory:")
    manager = VectorStoreManager(client=client)

    asset = ImageMetadata(
        asset_id="f" * 64,
        filename="multimodal.jpg",
        file_path="data/multimodal.jpg",
        file_size_bytes=1000,
        width=100,
        height=100,
        image_format="JPEG",
        color_mode="RGB",
        aspect_ratio=1.0,
        ingested_at=datetime.now(timezone.utc),
    )

    try:
        for store in [
            manager.dinov2_store,
            manager.clip_store,
        ]:
            vectors = np.zeros(
                (1, store.vector_size),
                dtype=np.float32,
            )

            vectors[0, 0] = 1.0

            metadata = [
                EmbeddingMetadata(
                    asset_id=asset.asset_id,
                    filename=asset.filename,
                    file_path=asset.file_path,
                    model_name=store.model_name,
                    embedding_dim=store.vector_size,
                    normalized=True,
                    vector_index=0,
                    extracted_at=datetime.now(timezone.utc),
                )
            ]

            store.upsert_embeddings(
                vectors=vectors,
                metadata=metadata,
            )

        yield manager, asset

    finally:
        manager.close()
        client.close()


def synchronize_both(session, manager, asset):
    for store in [
        manager.dinov2_store,
        manager.clip_store,
    ]:
        synchronize_metadata(
            session=session,
            store=store,
            assets=[asset],
        )

    session.flush()


def test_one_asset_two_embeddings(
    db_session,
    multimodal_data,
):
    manager, asset = multimodal_data

    synchronize_both(
        db_session,
        manager,
        asset,
    )

    assets = db_session.scalars(
        select(Asset).where(Asset.asset_id == asset.asset_id)
    ).all()

    embeddings = db_session.scalars(
        select(EmbeddingRecord).where(EmbeddingRecord.asset_id == asset.asset_id)
    ).all()

    assert len(assets) == 1
    assert len(embeddings) == 2


def test_embedding_dimensions(
    db_session,
    multimodal_data,
):
    manager, asset = multimodal_data

    synchronize_both(
        db_session,
        manager,
        asset,
    )

    records = db_session.scalars(
        select(EmbeddingRecord).where(EmbeddingRecord.asset_id == asset.asset_id)
    ).all()

    assert {record.vector_dim for record in records} == {384, 512}


def test_multimodal_sync_idempotency(
    db_session,
    multimodal_data,
):
    manager, asset = multimodal_data

    synchronize_both(db_session, manager, asset)
    synchronize_both(db_session, manager, asset)

    records = db_session.scalars(
        select(EmbeddingRecord).where(EmbeddingRecord.asset_id == asset.asset_id)
    ).all()

    assert len(records) == 2


def test_multimodal_collection_names(
    db_session,
    multimodal_data,
):
    manager, asset = multimodal_data

    synchronize_both(
        db_session,
        manager,
        asset,
    )

    records = db_session.scalars(
        select(EmbeddingRecord).where(EmbeddingRecord.asset_id == asset.asset_id)
    ).all()

    assert {record.collection_name for record in records} == {
        "visual_assets_dinov2",
        "visual_assets_clip",
    }
