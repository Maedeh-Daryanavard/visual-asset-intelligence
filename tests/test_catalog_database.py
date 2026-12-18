"""Model-free checks of catalog queries on the migrated PostgreSQL test DB."""

import os
from uuid import uuid4

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")

from sqlalchemy import select, text  # noqa: E402
from sqlalchemy.exc import DBAPIError  # noqa: E402

from visual_asset_intelligence.agent.live_runtime import read_only_session  # noqa: E402
from visual_asset_intelligence.database.catalog_queries import (  # noqa: E402
    CatalogQueryService,
)
from visual_asset_intelligence.database.models import (  # noqa: E402
    Asset,
    VisualMetadataRecord,
)
from visual_asset_intelligence.schemas.catalog_query import CatalogQuery  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.getenv("VAI_RUN_DB_TESTS") != "1",
    reason="PostgreSQL integration tests are disabled.",
)


@pytest.fixture
def version():
    with read_only_session() as session:
        assert session.scalar(text("SELECT current_database()")) == (
            "visual_asset_intelligence_test"
        ), "A dedicated PostgreSQL test database is required."
        assert session.scalar(text("SHOW transaction_read_only")) == "on"
    return f"catalog-test-{uuid4().hex}"


def test_catalog_read_only_transaction_rejects_update(version):
    with read_only_session() as session:
        assert session.scalar(text("SHOW transaction_read_only")) == "on"
        assert session.scalar(text("SHOW statement_timeout")) == "15s"
        # Empty predicate: even a misconfigured transaction cannot update rows.
        with pytest.raises(DBAPIError) as error:
            session.execute(text("UPDATE assets SET filename = filename WHERE FALSE"))
        assert error.value.orig.sqlstate == "25006"


def test_catalog_count_and_coverage_on_postgresql(version):
    with read_only_session() as session:
        ids = set(session.scalars(select(Asset.asset_id)))
        statuses = {}
        for asset_id, review_status in session.execute(
            select(VisualMetadataRecord.asset_id, VisualMetadataRecord.review_status)
        ):
            statuses.setdefault(review_status, set()).add(asset_id)

    approved = statuses.get("approved", set())
    unreviewed = statuses.get("unreviewed", set())
    service = CatalogQueryService(aesthetic_model_version=version)
    count = service.execute(CatalogQuery(operation="asset_count"))
    assert count.rows == [{"asset_count": len(ids)}]
    assert count.model_version is None
    coverage = service.execute(CatalogQuery(operation="visual_metadata_coverage"))
    assert coverage.rows == [
        {
            "catalog_assets": len(ids),
            "with_nonrejected_metadata": len(approved | unreviewed),
            "with_approved_metadata": len(approved),
            "with_unreviewed_metadata": len(unreviewed),
        }
    ]
    assert coverage.model_version is None


def test_catalog_missing_version_returns_empty_results(version):
    service = CatalogQueryService(aesthetic_model_version=version)
    for operation, parameters, expected in (
        ("scene_count", {"scene": "plant"}, [{"scene": "plant", "asset_count": 0}]),
        ("scene_distribution", {}, []),
        (
            "aesthetic_summary",
            {},
            [
                {
                    "asset_count": 0,
                    "mean_score": None,
                    "min_score": None,
                    "max_score": None,
                }
            ],
        ),
        ("top_aesthetic", {"limit": 1}, []),
    ):
        result = service.execute(CatalogQuery(operation=operation, **parameters))
        assert result.model_version == version
        assert result.rows == expected
