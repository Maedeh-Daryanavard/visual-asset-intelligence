"""Integration tests for PostgreSQL and multimodal hybrid retrieval."""

import os
from datetime import datetime, timezone
from uuid import uuid4

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("qdrant_client")

from PIL import Image  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from sqlalchemy import select, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from visual_asset_intelligence.database.models import Asset  # noqa: E402
from visual_asset_intelligence.database.repositories.asset_repository import (  # noqa: E402
    AssetRepository,
)
from visual_asset_intelligence.database.repositories.metadata_filter_repository import (  # noqa: E402
    MetadataFilterRepository,
)
from visual_asset_intelligence.database.session import get_engine  # noqa: E402
from visual_asset_intelligence.database.vector_store_manager import (  # noqa: E402
    VectorStoreManager,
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
from visual_asset_intelligence.schemas.image import ImageMetadata  # noqa: E402
from visual_asset_intelligence.schemas.metadata_filter import (  # noqa: E402
    MetadataFilter,
)
from visual_asset_intelligence.schemas.uploaded_hybrid_search import (  # noqa: E402
    UploadedHybridSearchRequest,
)
from visual_asset_intelligence.services.metadata_sync import (  # noqa: E402
    synchronize_metadata,
)

pytestmark = pytest.mark.skipif(
    os.getenv("VAI_RUN_DB_TESTS") != "1",
    reason="PostgreSQL integration tests are disabled.",
)


def make_vector(dimension, index):
    vector = np.zeros(dimension, dtype=np.float32)
    vector[index] = 1.0
    return vector


@pytest.fixture
def db_session():
    engine = get_engine()

    assert engine.url.database == "visual_asset_intelligence_test", (
        "Integration tests must use the dedicated test database."
    )

    with engine.connect() as connection:
        database = connection.execute(text("SELECT current_database()")).scalar_one()

        assert database == "visual_asset_intelligence_test"

        connection.rollback()
        transaction = connection.begin()

        session = Session(
            bind=connection,
            expire_on_commit=False,
        )

        try:
            yield session
        finally:
            session.close()

            if transaction.is_active:
                transaction.rollback()


@pytest.fixture
def integration_context(db_session, monkeypatch):
    client = QdrantClient(":memory:")
    manager = VectorStoreManager(client=client)

    specifications = [
        ("landscape.jpg", 640, 480, "JPEG"),
        ("portrait.jpg", 480, 640, "JPEG"),
        ("square.png", 256, 256, "PNG"),
        ("wide.jpg", 800, 400, "JPEG"),
    ]

    assets = []

    for filename, width, height, image_format in specifications:
        asset = ImageMetadata(
            asset_id=uuid4().hex + uuid4().hex,
            filename=filename,
            file_path=f"synthetic/{filename}",
            file_size_bytes=10000,
            width=width,
            height=height,
            image_format=image_format,
            color_mode="RGB",
            aspect_ratio=width / height,
            ingested_at=datetime.now(timezone.utc),
        )

        AssetRepository(db_session).upsert(asset)
        assets.append(asset)

    db_session.flush()

    for store in [manager.dinov2_store, manager.clip_store]:
        dimension = store.vector_size

        vectors = np.stack(
            [make_vector(dimension, index) for index in range(len(assets))]
        )

        metadata = [
            EmbeddingMetadata(
                asset_id=asset.asset_id,
                filename=asset.filename,
                file_path=asset.file_path,
                model_name=store.model_name,
                embedding_dim=dimension,
                normalized=True,
                vector_index=index,
                extracted_at=datetime.now(timezone.utc),
            )
            for index, asset in enumerate(assets)
        ]

        store.upsert_embeddings(vectors, metadata)

        synchronize_metadata(
            db_session,
            store,
            assets,
        )

    db_session.flush()

    # Use the same PostgreSQL transaction for filtering.
    # The repository itself is not mocked.
    from contextlib import nullcontext

    monkeypatch.setattr(
        "visual_asset_intelligence.database.session.create_session",
        lambda: nullcontext(db_session),
    )

    # Replace neural-network inference with deterministic vectors.
    monkeypatch.setattr(
        "visual_asset_intelligence.retrieval.semantic_search.embed_text_query",
        lambda query: make_vector(512, 0),
    )

    monkeypatch.setattr(
        "visual_asset_intelligence.services.embedding_service.embed_query_image",
        lambda image: make_vector(384, 0),
    )

    try:
        yield {
            "session": db_session,
            "manager": manager,
            "engine": HybridSearchEngine(manager),
            "assets": assets,
        }
    finally:
        manager.close()
        client.close()


def test_real_postgresql_orientation_filter(integration_context):
    context = integration_context
    assets = context["assets"]

    repository = MetadataFilterRepository(context["session"])

    ids = repository.find_asset_ids(MetadataFilter(orientation="landscape"))

    assert assets[0].asset_id in ids
    assert assets[3].asset_id in ids
    assert assets[1].asset_id not in ids
    assert assets[2].asset_id not in ids


def test_real_postgresql_combined_filter(integration_context):
    context = integration_context
    assets = context["assets"]

    repository = MetadataFilterRepository(context["session"])

    ids = repository.find_asset_ids(
        MetadataFilter(
            image_format="JPEG",
            orientation="landscape",
            min_width=700,
        )
    )

    assert assets[3].asset_id in ids
    assert assets[0].asset_id not in ids
    assert assets[1].asset_id not in ids
    assert assets[2].asset_id not in ids


def test_multimodal_vector_counts(integration_context):
    manager = integration_context["manager"]

    assert manager.dinov2_store.count() == 4
    assert manager.clip_store.count() == 4


def test_filtered_semantic_retrieval(integration_context):
    context = integration_context

    result = context["engine"].search(
        HybridSearchRequest(
            query="A landscape image",
            top_k=4,
            candidate_k=4,
            filters=MetadataFilter(
                orientation="landscape",
                image_format="JPEG",
            ),
        )
    )

    expected_ids = {
        context["assets"][0].asset_id,
        context["assets"][3].asset_id,
    }

    assert result.count == 2
    assert result.visual_candidates == 0
    assert result.semantic_candidates == 2

    assert {item.asset_id for item in result.results} == expected_ids


def test_filtered_indexed_hybrid_retrieval(integration_context):
    context = integration_context

    result = context["engine"].search(
        HybridSearchRequest(
            asset_id=context["assets"][1].asset_id,
            query="A landscape image",
            top_k=4,
            candidate_k=4,
            visual_weight=0.5,
            semantic_weight=0.5,
            filters=MetadataFilter(orientation="landscape"),
        )
    )

    expected_ids = {
        context["assets"][0].asset_id,
        context["assets"][3].asset_id,
    }

    assert result.query_source == "indexed"
    assert result.visual_candidates == 2
    assert result.semantic_candidates == 2
    assert result.unique_candidates == 2
    assert result.count == 2

    assert {item.asset_id for item in result.results} == expected_ids


def test_filtered_query_exclusion(integration_context):
    context = integration_context
    query_asset = context["assets"][0]

    result = context["engine"].search(
        HybridSearchRequest(
            asset_id=query_asset.asset_id,
            query="A landscape image",
            top_k=4,
            candidate_k=4,
            exclude_self=True,
            filters=MetadataFilter(orientation="landscape"),
        )
    )

    assert result.count == 1
    assert result.results[0].asset_id == context["assets"][3].asset_id

    assert all(item.asset_id != query_asset.asset_id for item in result.results)


def test_real_empty_metadata_filter(integration_context):
    context = integration_context

    result = context["engine"].search(
        HybridSearchRequest(
            query="A landscape image",
            filters=MetadataFilter(min_width=100000),
        )
    )

    assert result.eligible_assets == 0
    assert result.count == 0
    assert result.results == []
    assert result.semantic_latency_ms == 0
    assert result.visual_latency_ms == 0


def test_uploaded_hybrid_with_real_filters(
    integration_context,
    tmp_path,
):
    context = integration_context

    query_path = tmp_path / "external_query.png"

    Image.new(
        "RGB",
        (128, 128),
        color="green",
    ).save(query_path)

    result = context["engine"].search_uploaded_image(
        image_path=query_path,
        request=UploadedHybridSearchRequest(
            query="A landscape image",
            top_k=4,
            candidate_k=4,
            filters=MetadataFilter(orientation="landscape"),
        ),
    )

    assert result.query_source == "uploaded"
    assert result.count == 2

    assert {item.asset_id for item in result.results} == {
        context["assets"][0].asset_id,
        context["assets"][3].asset_id,
    }


def test_uploaded_query_does_not_modify_databases(
    integration_context,
    tmp_path,
):
    context = integration_context
    session = context["session"]
    manager = context["manager"]

    before = set(session.scalars(select(Asset.asset_id)).all())

    query_path = tmp_path / "new_query.png"

    Image.new(
        "RGB",
        (128, 128),
        color="blue",
    ).save(query_path)

    result = context["engine"].search_uploaded_image(
        image_path=query_path,
        request=UploadedHybridSearchRequest(
            query="A landscape image",
            top_k=4,
            candidate_k=4,
        ),
    )

    after = set(session.scalars(select(Asset.asset_id)).all())

    assert before == after
    assert result.query_asset_id not in after
    assert manager.dinov2_store.count() == 4
    assert manager.clip_store.count() == 4


def test_transaction_rollback():
    engine = get_engine()

    assert engine.url.database == "visual_asset_intelligence_test"

    asset_id = uuid4().hex + uuid4().hex

    metadata = ImageMetadata(
        asset_id=asset_id,
        filename="rollback_test.jpg",
        file_path="synthetic/rollback_test.jpg",
        file_size_bytes=1000,
        width=100,
        height=100,
        image_format="JPEG",
        color_mode="RGB",
        aspect_ratio=1.0,
        ingested_at=datetime.now(timezone.utc),
    )

    with Session(engine) as session:
        database = session.execute(text("SELECT current_database()")).scalar_one()

        assert database == "visual_asset_intelligence_test"

        AssetRepository(session).upsert(metadata)
        session.flush()

        assert session.get(Asset, asset_id) is not None

        session.rollback()

    with Session(engine) as session:
        assert session.get(Asset, asset_id) is None
