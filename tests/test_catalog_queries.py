"""Compile PostgreSQL templates and test query semantics using in-memory SQLite."""

from contextlib import contextmanager
from datetime import datetime, timezone

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import (  # noqa: E402
    Column,
    MetaData,
    String,
    Table,
    create_engine,
)
from sqlalchemy.dialects import postgresql  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402
from sqlalchemy.sql import Select  # noqa: E402

from visual_asset_intelligence.database.catalog_queries import (  # noqa: E402
    AESTHETIC_MODEL,
    CatalogQueryService,
    compile_catalog_query,
    parameterized_sql,
)
from visual_asset_intelligence.database.models import (  # noqa: E402
    AestheticPredictionRecord,
    Asset,
)
from visual_asset_intelligence.schemas.catalog_query import CatalogQuery  # noqa: E402

VERSION = "trusted-version"
ASSET_IDS = [char * 64 for char in "abcde"]


def test_compiler_binds_values():
    version = "version-' not an expression"
    query = CatalogQuery(operation="top_aesthetic", scene="landscape", limit=3)
    statement = compile_catalog_query(query, aesthetic_model_version=version)
    assert isinstance(statement, Select)
    compiled = statement.compile(dialect=postgresql.dialect())
    assert version not in str(compiled)
    assert version in compiled.params.values()
    assert "landscape" in compiled.params.values()
    assert 3 in compiled.params.values()
    assert "file_path" not in str(compiled)
    assert "user_profiles" not in str(compiled)
    assert parameterized_sql(query, aesthetic_model_version=version) == str(compiled)


def test_compiler_revalidates_constructed_objects():
    from pydantic import ValidationError

    query = CatalogQuery.model_construct(operation="top_aesthetic", limit=10000)
    with pytest.raises(ValidationError):
        compile_catalog_query(query, aesthetic_model_version=VERSION)
    with pytest.raises(TypeError):
        compile_catalog_query("SELECT * FROM assets", aesthetic_model_version=VERSION)


@pytest.fixture
def service():
    engine = create_engine("sqlite://")
    # JSONB cannot be created in SQLite. The real metadata query uses only
    # these two columns; the PostgreSQL smoke validates the actual table.
    metadata_projection = Table(
        "visual_metadata_predictions",
        MetaData(),
        Column("asset_id", String(64)),
        Column("review_status", String(16)),
    )
    try:
        Asset.__table__.create(engine)
        AestheticPredictionRecord.__table__.create(engine)
        metadata_projection.create(engine)
        now = datetime.now(timezone.utc)
        with Session(engine) as session:
            for index, asset_id in enumerate(ASSET_IDS):
                session.add(
                    Asset(
                        asset_id=asset_id,
                        filename=f"sample-{index}.jpg",
                        file_path=f"private/{index}.jpg",
                        file_size_bytes=1000,
                        width=100,
                        height=100,
                        image_format="JPEG",
                        color_mode="RGB",
                        aspect_ratio=1.0,
                        ingested_at=now,
                    )
                )
            session.flush()

            def add_prediction(index, scene, score, version=VERSION):
                session.add(
                    AestheticPredictionRecord(
                        asset_id=ASSET_IDS[index],
                        model_name=AESTHETIC_MODEL,
                        model_version=version,
                        overall_score=score,
                        scene_label=scene,
                        scene_class_index=0,
                        scene_confidence=0.8,
                        inference_time_ms=1.0,
                        predicted_at=now,
                    )
                )
                session.flush()

            # Same timestamp: higher record ID wins. Other versions do not.
            add_prediction(0, "human", 0.1)
            add_prediction(0, "landscape", 0.8)
            add_prediction(0, "plant", 0.99, "different-version")
            add_prediction(1, "landscape", 0.8)
            add_prediction(2, "unknown-label", 0.2)
            add_prediction(3, "human", 0.6)
            add_prediction(4, "plant", 1.0, "different-version")
            session.execute(
                metadata_projection.insert(),
                [
                    {"asset_id": ASSET_IDS[0], "review_status": "approved"},
                    {"asset_id": ASSET_IDS[0], "review_status": "unreviewed"},
                    {"asset_id": ASSET_IDS[0], "review_status": "unreviewed"},
                    {"asset_id": ASSET_IDS[1], "review_status": "unreviewed"},
                    {"asset_id": ASSET_IDS[2], "review_status": "rejected"},
                ],
            )
            session.commit()

        @contextmanager
        def factory():
            with Session(engine) as session:
                yield session

        yield CatalogQueryService(
            aesthetic_model_version=VERSION, session_factory=factory
        )
    finally:
        engine.dispose()


def test_count_and_latest_prediction_scope(service):
    count = service.execute(CatalogQuery(operation="asset_count"))
    assert count.rows == [{"asset_count": 5}]
    assert count.model_version is None

    result = service.execute(CatalogQuery(operation="scene_distribution"))
    assert result.model_version == VERSION
    assert result.rows == [
        {"scene": "human", "asset_count": 1},
        {"scene": "landscape", "asset_count": 2},
        {"scene": "unrecognized", "asset_count": 1},
    ]
    empty = service.execute(CatalogQuery(operation="scene_count", scene="plant"))
    assert empty.rows == [{"scene": "plant", "asset_count": 0}]


def test_summary_and_empty_scene(service):
    summary = service.execute(CatalogQuery(operation="aesthetic_summary"))
    (row,) = summary.rows
    assert row["asset_count"] == 4
    assert row["mean_score"] == pytest.approx(0.6)
    assert row["min_score"] == pytest.approx(0.2)
    assert row["max_score"] == pytest.approx(0.8)
    empty = service.execute(CatalogQuery(operation="aesthetic_summary", scene="plant"))
    assert empty.rows == [
        {
            "asset_count": 0,
            "mean_score": None,
            "min_score": None,
            "max_score": None,
        }
    ]


def test_rank_bounds_stable_tie_break_and_no_path(service):
    result = service.execute(
        CatalogQuery(operation="top_aesthetic", scene="landscape", limit=2)
    )
    assert [row["asset_id"] for row in result.rows] == ASSET_IDS[:2]
    assert all("file_path" not in row for row in result.rows)
    empty = service.execute(
        CatalogQuery(operation="top_aesthetic", scene="plant", limit=1)
    )
    assert empty.rows == []


def test_distinct_coverage_excludes_rejected(service):
    result = service.execute(CatalogQuery(operation="visual_metadata_coverage"))
    assert result.rows == [
        {
            "catalog_assets": 5,
            "with_nonrejected_metadata": 2,
            "with_approved_metadata": 1,
            "with_unreviewed_metadata": 2,
        }
    ]
    assert result.model_version is None
