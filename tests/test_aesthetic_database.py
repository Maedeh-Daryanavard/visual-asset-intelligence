import os
from datetime import datetime, timezone

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from visual_asset_intelligence.database.models import (
    AestheticPredictionRecord,
    AttributePredictionRecord,
)
from visual_asset_intelligence.database.repositories.aesthetic_repository import (
    AestheticRepository,
)
from visual_asset_intelligence.database.repositories.asset_repository import (
    AssetRepository,
)
from visual_asset_intelligence.database.session import get_engine
from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)
from visual_asset_intelligence.schemas.image import ImageMetadata

pytestmark = pytest.mark.skipif(
    os.getenv("VAI_RUN_DB_TESTS") != "1",
    reason="PostgreSQL integration tests are disabled.",
)


ATTRIBUTE_NAMES = (
    "BalancingElements",
    "ColorHarmony",
    "Content",
    "DoF",
    "Light",
    "MotionBlur",
    "Object",
    "Repetition",
    "RuleOfThirds",
    "Symmetry",
    "VividColor",
)


@pytest.fixture
def db_session():
    engine = get_engine()

    database_name = engine.url.database or ""

    if not database_name.endswith("_test"):
        pytest.fail("Database tests require a dedicated test database.")

    with engine.connect() as connection:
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
def sample_asset(db_session):
    metadata = ImageMetadata(
        asset_id="c" * 64,
        filename="sample.jpg",
        file_path="data/raw/images/sample.jpg",
        file_size_bytes=1000,
        width=320,
        height=240,
        image_format="JPEG",
        color_mode="RGB",
        aspect_ratio=320 / 240,
        ingested_at=datetime.now(timezone.utc),
    )

    AssetRepository(db_session).upsert(metadata)

    return metadata


@pytest.fixture
def sample_prediction(sample_asset):
    return AestheticPrediction(
        asset_id=sample_asset.asset_id,
        model_name="scene-aware-vit",
        model_version="test-v1",
        overall_score=0.75,
        scene=ScenePrediction(
            label="landscape",
            class_index=5,
            confidence=0.9,
        ),
        attributes=[
            AttributePrediction(
                name=name,
                score=0.5,
            )
            for name in ATTRIBUTE_NAMES
        ],
        inference_time_ms=100.0,
        predicted_at=datetime.now(timezone.utc),
    )


def test_save_aesthetic_prediction(
    db_session,
    sample_prediction,
):
    repository = AestheticRepository(db_session)

    repository.save(sample_prediction)
    db_session.flush()

    result = repository.get_latest(
        sample_prediction.asset_id,
        sample_prediction.model_name,
        sample_prediction.model_version,
    )

    assert result is not None
    assert result.overall_score == pytest.approx(0.75)
    assert result.scene_label == "landscape"
    assert len(result.attributes) == 11


def test_attribute_records(
    db_session,
    sample_prediction,
):
    repository = AestheticRepository(db_session)
    repository.save(sample_prediction)
    db_session.flush()

    record = repository.get_latest(
        sample_prediction.asset_id,
        sample_prediction.model_name,
        sample_prediction.model_version,
    )

    count = db_session.scalar(
        select(func.count())
        .select_from(AttributePredictionRecord)
        .where(AttributePredictionRecord.prediction_id == record.id)
    )

    assert count == 11


def test_prediction_history(
    db_session,
    sample_prediction,
):
    repository = AestheticRepository(db_session)

    repository.save(sample_prediction)

    updated = sample_prediction.model_copy(
        update={
            "overall_score": 0.85,
            "predicted_at": datetime.now(timezone.utc),
        }
    )

    repository.save(updated)
    db_session.flush()

    count = db_session.scalar(
        select(func.count())
        .select_from(AestheticPredictionRecord)
        .where(AestheticPredictionRecord.asset_id == sample_prediction.asset_id)
    )

    latest = repository.get_latest(
        sample_prediction.asset_id,
        sample_prediction.model_name,
        sample_prediction.model_version,
    )

    assert count == 2
    assert latest.overall_score == pytest.approx(0.85)


def test_missing_prediction(db_session):
    repository = AestheticRepository(db_session)

    result = repository.get_latest(
        "d" * 64,
        "scene-aware-vit",
        "test-v1",
    )

    assert result is None
