"""PostgreSQL integration tests for batch aesthetic prediction retrieval."""

import os
from datetime import datetime, timedelta, timezone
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
)
from visual_asset_intelligence.database.repositories.aesthetic_repository import (  # noqa: E402, E501
    AestheticRepository,
)
from visual_asset_intelligence.database.session import (  # noqa: E402
    get_engine,
)

pytestmark = pytest.mark.skipif(
    os.getenv("VAI_RUN_DB_TESTS") != "1",
    reason="PostgreSQL integration tests are disabled.",
)

MODEL_NAME = "scene-aware-vit"
MODEL_VERSION = "test-v1"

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
def asset_ids(session):
    """Create isolated synthetic assets."""

    ids = []

    for index in range(3):
        asset_id = uuid4().hex + uuid4().hex

        asset = Asset(
            asset_id=asset_id,
            filename=f"batch_test_{index}.jpg",
            file_path=f"data/raw/images/batch_test_{index}.jpg",
            file_size_bytes=1000,
            width=256,
            height=256,
            image_format="JPEG",
            color_mode="RGB",
            aspect_ratio=1.0,
            ingested_at=BASE_TIME,
        )

        session.add(asset)

        ids.append(asset_id)

    session.flush()

    return ids


def insert_prediction(
    session,
    asset_id,
    score=0.5,
    predicted_at=BASE_TIME,
    model_name=MODEL_NAME,
    model_version=MODEL_VERSION,
):
    """Insert a controlled historical prediction."""

    record = AestheticPredictionRecord(
        asset_id=asset_id,
        model_name=model_name,
        model_version=model_version,
        overall_score=score,
        scene_label="landscape",
        scene_class_index=5,
        scene_confidence=0.9,
        inference_time_ms=100.0,
        predicted_at=predicted_at,
    )

    session.add(record)

    session.flush()

    return record


def get_batch(repository, asset_ids):
    """Retrieve predictions using the default test model."""

    return repository.get_latest_batch(
        asset_ids,
        MODEL_NAME,
        MODEL_VERSION,
    )


@pytest.fixture
def executed_statements(session):
    """Count SQL statements on the test connection."""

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
        yield statements

    finally:
        event.remove(
            connection,
            "before_cursor_execute",
            before_cursor_execute,
        )


def test_latest_prediction_selected(session, asset_ids):
    repository = AestheticRepository(session)

    asset_id = asset_ids[0]

    latest = insert_prediction(
        session,
        asset_id,
        score=0.8,
        predicted_at=BASE_TIME + timedelta(days=1),
    )

    older = insert_prediction(
        session,
        asset_id,
        score=0.3,
        predicted_at=BASE_TIME,
    )

    assert older.id > latest.id

    result = get_batch(repository, [asset_id])

    assert result[asset_id].id == latest.id

    assert result[asset_id].overall_score == pytest.approx(0.8)


def test_timestamp_tie_uses_highest_id(session, asset_ids):
    repository = AestheticRepository(session)

    asset_id = asset_ids[0]

    first = insert_prediction(
        session,
        asset_id,
        score=0.4,
    )

    second = insert_prediction(
        session,
        asset_id,
        score=0.9,
    )

    assert first.predicted_at == second.predicted_at

    assert second.id > first.id

    result = get_batch(repository, [asset_id])

    assert result[asset_id].id == second.id


def test_model_name_isolation(session, asset_ids):
    repository = AestheticRepository(session)

    asset_id = asset_ids[0]

    expected = insert_prediction(
        session,
        asset_id,
        score=0.6,
    )

    insert_prediction(
        session,
        asset_id,
        score=0.95,
        model_name="hybrid-ann-snn",
        predicted_at=BASE_TIME + timedelta(days=2),
    )

    result = get_batch(repository, [asset_id])

    assert result[asset_id].id == expected.id

    assert result[asset_id].model_name == MODEL_NAME


def test_model_version_isolation(session, asset_ids):
    repository = AestheticRepository(session)

    asset_id = asset_ids[0]

    expected = insert_prediction(
        session,
        asset_id,
        score=0.6,
    )

    insert_prediction(
        session,
        asset_id,
        score=0.95,
        model_version="test-v2",
        predicted_at=BASE_TIME + timedelta(days=2),
    )

    result = get_batch(repository, [asset_id])

    assert result[asset_id].id == expected.id

    assert result[asset_id].model_version == MODEL_VERSION


def test_latest_prediction_per_asset(session, asset_ids):
    repository = AestheticRepository(session)

    expected = {}

    for index, asset_id in enumerate(asset_ids):
        insert_prediction(
            session,
            asset_id,
            score=0.2,
        )

        record = insert_prediction(
            session,
            asset_id,
            score=0.6 + index * 0.1,
            predicted_at=BASE_TIME + timedelta(days=1),
        )

        expected[asset_id] = record.id

    result = get_batch(repository, asset_ids)

    assert len(result) == 3

    assert {asset_id: record.id for asset_id, record in result.items()} == expected


def test_duplicate_asset_ids(session, asset_ids):
    repository = AestheticRepository(session)

    first, second, _ = asset_ids

    insert_prediction(session, first)
    insert_prediction(session, second)

    result = get_batch(
        repository,
        [first, first, second, second],
    )

    assert set(result) == {first, second}

    assert len(result) == 2


def test_unknown_asset_ids(session, asset_ids):
    repository = AestheticRepository(session)

    known_id = asset_ids[0]

    unknown_id = uuid4().hex + uuid4().hex

    insert_prediction(session, known_id)

    result = get_batch(
        repository,
        [known_id, unknown_id],
    )

    assert set(result) == {known_id}


def test_asset_without_prediction(session, asset_ids):
    repository = AestheticRepository(session)

    first, second, third = asset_ids

    insert_prediction(session, first)

    result = get_batch(
        repository,
        [first, second, third],
    )

    assert set(result) == {first}


def test_unavailable_model_version(session, asset_ids):
    repository = AestheticRepository(session)

    insert_prediction(session, asset_ids[0])

    result = repository.get_latest_batch(
        asset_ids,
        MODEL_NAME,
        "unavailable-version",
    )

    assert result == {}


def test_unavailable_model_name(session, asset_ids):
    repository = AestheticRepository(session)

    insert_prediction(session, asset_ids[0])

    result = repository.get_latest_batch(
        asset_ids,
        "unavailable-model",
        MODEL_VERSION,
    )

    assert result == {}


def test_empty_input_executes_no_sql(
    session,
    executed_statements,
):
    repository = AestheticRepository(session)

    executed_statements.clear()

    result = get_batch(repository, [])

    assert result == {}

    assert executed_statements == []


def test_batch_executes_one_sql_statement(
    session,
    asset_ids,
    executed_statements,
):
    repository = AestheticRepository(session)

    for asset_id in asset_ids:
        insert_prediction(session, asset_id)

        insert_prediction(
            session,
            asset_id,
            predicted_at=BASE_TIME + timedelta(days=1),
        )

    session.expire_all()

    executed_statements.clear()

    result = get_batch(repository, asset_ids)

    assert len(result) == 3

    assert len(executed_statements) == 1

    assert executed_statements[0].lstrip().upper().startswith("SELECT")


def test_single_and_batch_prediction_parity(
    session,
    asset_ids,
):
    repository = AestheticRepository(session)

    for asset_id in asset_ids:
        insert_prediction(
            session,
            asset_id,
            score=0.3,
        )

        insert_prediction(
            session,
            asset_id,
            score=0.7,
            predicted_at=BASE_TIME + timedelta(days=1),
        )

        insert_prediction(
            session,
            asset_id,
            score=0.9,
            model_version="test-v2",
            predicted_at=BASE_TIME + timedelta(days=2),
        )

    batch = get_batch(repository, asset_ids)

    for asset_id in asset_ids:
        single = repository.get_latest(
            asset_id,
            MODEL_NAME,
            MODEL_VERSION,
        )

        assert single is not None

        assert batch[asset_id].id == single.id

        assert batch[asset_id].overall_score == single.overall_score


def test_batch_query_count_vs_individual_queries(
    session,
    asset_ids,
    executed_statements,
):
    repository = AestheticRepository(session)

    for asset_id in asset_ids:
        insert_prediction(session, asset_id)

    session.expire_all()

    executed_statements.clear()

    individual = {
        asset_id: repository.get_latest(
            asset_id,
            MODEL_NAME,
            MODEL_VERSION,
        )
        for asset_id in asset_ids
    }

    individual_query_count = len(executed_statements)

    session.expire_all()

    executed_statements.clear()

    batch = get_batch(repository, asset_ids)

    batch_query_count = len(executed_statements)

    assert individual_query_count == len(asset_ids)

    assert batch_query_count == 1

    assert {asset_id: record.id for asset_id, record in individual.items()} == {
        asset_id: record.id for asset_id, record in batch.items()
    }
