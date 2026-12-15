"""PostgreSQL integration tests for recommendation statistics."""

import os
from datetime import datetime, timezone
from uuid import uuid4

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")

from sqlalchemy import event, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from visual_asset_intelligence.database.models import (  # noqa: E402
    AestheticPredictionRecord,
    Asset,
    AttributePredictionRecord,
)
from visual_asset_intelligence.database.repositories import (  # noqa: E402
    recommendation_stats_repository,
)
from visual_asset_intelligence.database.session import (  # noqa: E402
    get_engine,
)

pytestmark = pytest.mark.skipif(
    os.getenv("VAI_RUN_DB_TESTS") != "1",
    reason="PostgreSQL integration tests are disabled.",
)

BASE_TIME = datetime(
    2026,
    1,
    1,
    tzinfo=timezone.utc,
)


@pytest.fixture
def session():
    """Use a dedicated database and rollback every test."""

    engine = get_engine()

    if engine.url.database != "visual_asset_intelligence_test":
        pytest.fail("A dedicated test database is required.")

    with engine.connect() as connection:
        database = connection.scalar(text("SELECT current_database()"))

        connection.rollback()

        if database != "visual_asset_intelligence_test":
            pytest.fail("Unsafe database connection.")

        transaction = connection.begin()

        db_session = Session(bind=connection)

        try:
            yield db_session

        finally:
            db_session.close()

            if transaction.is_active:
                transaction.rollback()


@pytest.fixture
def repository(session):
    """Create the real statistics repository."""

    return recommendation_stats_repository.RecommendationStatsRepository(session)


def insert_asset(session):
    """Insert a synthetic asset."""

    asset_id = uuid4().hex + uuid4().hex

    asset = Asset(
        asset_id=asset_id,
        filename=f"{asset_id}.jpg",
        file_path=f"synthetic/{asset_id}.jpg",
        file_size_bytes=1000,
        width=256,
        height=256,
        image_format="JPEG",
        color_mode="RGB",
        aspect_ratio=1.0,
        ingested_at=BASE_TIME,
    )

    session.add(asset)
    session.flush()

    return asset_id


def insert_prediction(
    session,
    asset_id,
    model_name,
    model_version="v1",
):
    """Insert a synthetic aesthetic prediction."""

    prediction = AestheticPredictionRecord(
        asset_id=asset_id,
        model_name=model_name,
        model_version=model_version,
        overall_score=0.8,
        scene_label="landscape",
        scene_class_index=5,
        scene_confidence=0.9,
        inference_time_ms=100.0,
        predicted_at=BASE_TIME,
    )

    session.add(prediction)
    session.flush()

    return prediction


def insert_attributes(session, prediction_id):
    """Insert three synthetic attribute records."""

    attributes = {
        "ColorHarmony": 0.8,
        "Content": 0.7,
        "Light": 0.9,
    }

    for name, score in attributes.items():
        session.add(
            AttributePredictionRecord(
                prediction_id=prediction_id,
                attribute_name=name,
                score=score,
            )
        )

    session.flush()


@pytest.fixture
def model_name():
    """Generate an isolated model identifier."""

    return f"test-model-{uuid4().hex}"


def get_model_statistics(
    statistics,
    model_name,
    model_version,
):
    """Find a specific model-version statistics record."""

    matches = [
        model
        for model in statistics.models
        if model.model_name == model_name and model.model_version == model_version
    ]

    assert len(matches) == 1

    return matches[0]


def test_total_asset_count(session, repository):
    before = repository.get_statistics()

    insert_asset(session)
    insert_asset(session)
    insert_asset(session)

    after = repository.get_statistics()

    assert after.total_assets == before.total_assets + 3


def test_total_prediction_count(
    session,
    repository,
    model_name,
):
    before = repository.get_statistics()

    asset_id = insert_asset(session)

    insert_prediction(session, asset_id, model_name)
    insert_prediction(session, asset_id, model_name)

    after = repository.get_statistics()

    assert after.aesthetic_predictions == before.aesthetic_predictions + 2


def test_unique_predicted_asset_count(
    session,
    repository,
    model_name,
):
    before = repository.get_statistics()

    first = insert_asset(session)
    second = insert_asset(session)

    insert_prediction(session, first, model_name)
    insert_prediction(session, first, model_name)
    insert_prediction(session, second, model_name)

    after = repository.get_statistics()

    assert after.aesthetic_predictions == before.aesthetic_predictions + 3

    assert after.predicted_assets == before.predicted_assets + 2


def test_attribute_prediction_count(
    session,
    repository,
    model_name,
):
    before = repository.get_statistics()

    asset_id = insert_asset(session)

    prediction = insert_prediction(
        session,
        asset_id,
        model_name,
    )

    insert_attributes(session, prediction.id)

    after = repository.get_statistics()

    assert after.attribute_predictions == before.attribute_predictions + 3


def test_statistics_grouped_by_model(
    session,
    repository,
    model_name,
):
    first = insert_asset(session)
    second = insert_asset(session)

    teacher_name = f"{model_name}-teacher"
    student_name = f"{model_name}-student"

    insert_prediction(session, first, teacher_name)
    insert_prediction(session, second, teacher_name)
    insert_prediction(session, first, student_name)

    statistics = repository.get_statistics()

    teacher = get_model_statistics(
        statistics,
        teacher_name,
        "v1",
    )

    student = get_model_statistics(
        statistics,
        student_name,
        "v1",
    )

    assert teacher.predicted_assets == 2
    assert teacher.prediction_count == 2

    assert student.predicted_assets == 1
    assert student.prediction_count == 1


def test_statistics_grouped_by_version(
    session,
    repository,
    model_name,
):
    first = insert_asset(session)
    second = insert_asset(session)

    insert_prediction(session, first, model_name, "v1")

    insert_prediction(session, second, model_name, "v1")

    insert_prediction(session, first, model_name, "v2")

    statistics = repository.get_statistics()

    version_one = get_model_statistics(
        statistics,
        model_name,
        "v1",
    )

    version_two = get_model_statistics(
        statistics,
        model_name,
        "v2",
    )

    assert version_one.predicted_assets == 2
    assert version_one.prediction_count == 2

    assert version_two.predicted_assets == 1
    assert version_two.prediction_count == 1


def test_historical_predictions_not_double_counted(
    session,
    repository,
    model_name,
):
    before = repository.get_statistics()

    asset_id = insert_asset(session)

    insert_prediction(session, asset_id, model_name)
    insert_prediction(session, asset_id, model_name)
    insert_prediction(session, asset_id, model_name)

    after = repository.get_statistics()

    model = get_model_statistics(
        after,
        model_name,
        "v1",
    )

    assert model.prediction_count == 3
    assert model.predicted_assets == 1

    assert after.predicted_assets == before.predicted_assets + 1


def test_assets_without_predictions(
    session,
    repository,
    model_name,
):
    before = repository.get_statistics()

    first = insert_asset(session)
    insert_asset(session)
    insert_asset(session)

    insert_prediction(session, first, model_name)

    after = repository.get_statistics()

    assert after.total_assets == before.total_assets + 3

    assert after.predicted_assets == before.predicted_assets + 1

    assert after.aesthetic_predictions == before.aesthetic_predictions + 1


def test_statistics_are_read_only(
    session,
    repository,
    model_name,
):
    asset_id = insert_asset(session)

    insert_prediction(session, asset_id, model_name)

    statements = []

    connection = session.connection()

    def before_cursor_execute(
        conn,
        cursor,
        statement,
        parameters,
        context,
        executemany,
    ):
        statements.append(statement)

    event.listen(
        connection,
        "before_cursor_execute",
        before_cursor_execute,
    )

    try:
        first = repository.get_statistics()
        second = repository.get_statistics()

    finally:
        event.remove(
            connection,
            "before_cursor_execute",
            before_cursor_execute,
        )

    assert first == second

    assert statements

    assert all(
        statement.lstrip().upper().startswith("SELECT") for statement in statements
    )


def test_statistics_execute_two_queries(
    session,
    repository,
    model_name,
):
    for _ in range(5):
        asset_id = insert_asset(session)

        insert_prediction(
            session,
            asset_id,
            model_name,
        )

    statements = []

    connection = session.connection()

    def before_cursor_execute(
        conn,
        cursor,
        statement,
        parameters,
        context,
        executemany,
    ):
        statements.append(statement)

    event.listen(
        connection,
        "before_cursor_execute",
        before_cursor_execute,
    )

    try:
        statistics = repository.get_statistics()

    finally:
        event.remove(
            connection,
            "before_cursor_execute",
            before_cursor_execute,
        )

    model = get_model_statistics(
        statistics,
        model_name,
        "v1",
    )

    assert model.predicted_assets == 5

    assert len(statements) == 2

    assert all(
        statement.lstrip().upper().startswith("SELECT") for statement in statements
    )
