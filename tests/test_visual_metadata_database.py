"""PostgreSQL integration tests for immutable VLM observations."""

import os
from datetime import datetime, timezone
from uuid import uuid4

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")

from sqlalchemy import select, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from visual_asset_intelligence.database.models import (  # noqa: E402
    Asset,
    VisualMetadataRecord,
)
from visual_asset_intelligence.database.repositories.visual_metadata_repository import (  # noqa: E402, E501
    VisualMetadataRepository,
)
from visual_asset_intelligence.database.session import get_engine  # noqa: E402
from visual_asset_intelligence.generation.metadata_import import MetadataBatch  # noqa: E402
from visual_asset_intelligence.generation.smolvlm import (  # noqa: E402
    MODEL_500_ID,
    MODEL_500_REVISION,
    MODEL_ID,
    MODEL_REVISION,
)
from visual_asset_intelligence.schemas.visual_metadata import VisualMetadata  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.getenv("VAI_RUN_DB_TESTS") != "1",
    reason="PostgreSQL integration tests are disabled.",
)


def make_metadata(
    asset_id,
    *,
    model=MODEL_500_ID,
    revision=MODEL_500_REVISION,
    caption="A tree.",
    elapsed_ms=1.0,
):
    def response(value):
        return {
            "provenance": {
                "provider": "smolvlm",
                "task": "vision",
                "model": model,
                "kind": "local",
            },
            "text": value,
            "usage": {"output_tokens": 5},
            "elapsed_ms": elapsed_ms,
        }

    return VisualMetadata(
        asset_id=asset_id,
        model_revision=revision,
        caption=caption,
        scene_label="plant",
        scene_status="accepted",
        objects=("tree",),
        objects_status="accepted",
        caption_response=response(caption),
        scene_response=response("plant"),
        objects_response=response("tree"),
    )


@pytest.fixture
def session():
    with get_engine().connect() as connection:
        database = connection.execute(text("SELECT current_database()")).scalar_one()
        if database != "visual_asset_intelligence_test":
            pytest.fail("A dedicated test database is required.")
        connection.rollback()
        transaction = connection.begin()
        try:
            with Session(bind=connection, expire_on_commit=False) as db_session:
                yield db_session
        finally:
            transaction.rollback()


def add_asset(session):
    asset_id = uuid4().hex + uuid4().hex
    session.add(
        Asset(
            asset_id=asset_id,
            filename="sample.jpg",
            file_path="sample.jpg",
            file_size_bytes=1000,
            width=100,
            height=100,
            image_format="JPEG",
            color_mode="RGB",
            aspect_ratio=1.0,
            ingested_at=datetime.now(timezone.utc),
        )
    )
    session.flush()
    return asset_id


def make_batch(*records):
    return MetadataBatch(records, {"manifest_sha256": "a" * 64})


def get_rows(session, asset_id):
    return session.scalars(
        select(VisualMetadataRecord).where(VisualMetadataRecord.asset_id == asset_id)
    ).all()


def test_save_and_idempotent_reimport(session):
    asset_id = add_asset(session)
    repo = VisualMetadataRepository(session)
    metadata = make_metadata(asset_id)
    assert repo.save_batch(make_batch(metadata)) == {"inserted": 1, "unchanged": 0}
    assert repo.save_batch(make_batch(metadata)) == {"inserted": 0, "unchanged": 1}
    assert repo.save_batch(make_batch(make_metadata(asset_id, elapsed_ms=8))) == {
        "inserted": 0,
        "unchanged": 1,
    }
    (row,) = get_rows(session, asset_id)
    assert row.review_status == "unreviewed"
    assert row.caption_budget_status == "below_limit"
    assert VisualMetadata.model_validate(row.payload) == metadata
    assert row.created_at is not None


def test_two_pinned_models_can_coexist(session):
    asset_id = add_asset(session)
    repo = VisualMetadataRepository(session)
    repo.save_batch(make_batch(make_metadata(asset_id)))
    repo.save_batch(
        make_batch(make_metadata(asset_id, model=MODEL_ID, revision=MODEL_REVISION))
    )
    assert len(get_rows(session, asset_id)) == 2


def test_missing_asset_no_partial_writes(session):
    asset_id = add_asset(session)
    repo = VisualMetadataRepository(session)
    missing = uuid4().hex + uuid4().hex
    with pytest.raises(ValueError, match="Missing catalog assets"):
        repo.save_batch(make_batch(make_metadata(asset_id), make_metadata(missing)))
    assert not get_rows(session, asset_id)


def test_conflicting_output_rolls_back_entire_batch(session):
    original_id = add_asset(session)
    new_id = add_asset(session)
    repo = VisualMetadataRepository(session)
    repo.save_batch(make_batch(make_metadata(original_id)))
    with pytest.raises(ValueError, match="Conflicting visual metadata"):
        repo.save_batch(
            make_batch(
                make_metadata(new_id),
                make_metadata(original_id, caption="A building."),
            )
        )
    assert not get_rows(session, new_id)
    (row,) = get_rows(session, original_id)
    assert row.caption == "A tree."


def test_coverage_is_version_specific_and_catalog_bounded(session):
    existing = add_asset(session)
    missing = uuid4().hex + uuid4().hex
    repository = VisualMetadataRepository(session)
    ids = {existing, missing}
    assert repository.catalog_asset_ids(ids) == {existing}
    assert repository.covered_asset_ids(ids, MODEL_500_ID) == set()
    repository.save_batch(make_batch(make_metadata(existing)))
    assert repository.covered_asset_ids(ids, MODEL_500_ID) == {existing}
    assert repository.covered_asset_ids(ids, MODEL_ID) == set()


def test_rejected_record_is_covered_and_not_reset(session):
    asset_id = add_asset(session)
    repository = VisualMetadataRepository(session)
    metadata = make_metadata(asset_id)
    repository.save_batch(make_batch(metadata))
    (row,) = get_rows(session, asset_id)
    row.review_status = "rejected"
    session.flush()
    assert repository.covered_asset_ids({asset_id}, MODEL_500_ID) == {asset_id}
    assert repository.save_batch(make_batch(metadata))["unchanged"] == 1
    assert row.review_status == "rejected"


def test_read_predictions_with_filters_and_detail(session):
    from visual_asset_intelligence.database.repositories.visual_metadata_reader import (  # noqa: E501
        PostgresVisualMetadataReader,
    )

    first_id = add_asset(session)
    empty_id = add_asset(session)
    repository = VisualMetadataRepository(session)
    repository.save_batch(make_batch(make_metadata(first_id)))
    repository.save_batch(
        make_batch(make_metadata(first_id, model=MODEL_ID, revision=MODEL_REVISION))
    )
    reader = PostgresVisualMetadataReader(session)
    assert reader.asset_exists(first_id)
    assert reader.asset_exists(empty_id)
    assert not reader.asset_exists(uuid4().hex + uuid4().hex)
    page1 = reader.list_predictions(asset_id=first_id, limit=1, offset=0)
    page2 = reader.list_predictions(asset_id=first_id, limit=1, offset=1)
    assert page1.total == page2.total == 2
    assert page1.count == page2.count == 1
    assert page1.predictions[0].prediction_id != page2.predictions[0].prediction_id
    filtered = reader.list_predictions(
        asset_id=first_id,
        limit=10,
        offset=0,
        model_name=MODEL_500_ID,
        review_status="unreviewed",
    )
    assert filtered.total == filtered.count == 1
    summary = filtered.predictions[0]
    assert summary.model_name == MODEL_500_ID
    assert summary.filename == "sample.jpg"
    detail = reader.get_prediction(summary.prediction_id)
    assert detail is not None
    assert detail.raw_evidence.asset_id == first_id
    assert detail.source_context.manifest_sha256 == "a" * 64
    assert reader.list_predictions(asset_id=empty_id, limit=10, offset=0).total == 0
    assert (
        reader.list_predictions(
            asset_id=first_id,
            limit=10,
            offset=0,
            review_status="approved",
        ).total
        == 0
    )
