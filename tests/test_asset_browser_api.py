"""Read-only asset API contracts without a live PostgreSQL server."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from visual_asset_intelligence.api import assets  # noqa: E402


@pytest.fixture
def browser(monkeypatch):
    row = {
        "asset_id": "a" * 64,
        "filename": "mountain.jpg",
        "file_size_bytes": 2048,
        "width": 200,
        "height": 100,
        "image_format": "JPEG",
        "color_mode": "RGB",
        "aspect_ratio": 2.0,
        "ingested_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
    }
    session = MagicMock()
    session.scalar.return_value = 15
    session.execute.return_value.mappings.return_value.all.return_value = [row]
    session.execute.return_value.mappings.return_value.one_or_none.return_value = row
    factory = MagicMock()
    factory.return_value.__enter__.return_value = session
    monkeypatch.setattr(assets, "create_session", factory)
    app = FastAPI()
    app.include_router(assets.router)
    return TestClient(app), session, factory


def test_paginated_metadata(browser):
    client, session, _ = browser
    response = client.get(
        "/assets",
        params={
            "limit": 1,
            "offset": 4,
            "filename": "mountain",
            "image_format": "JPEG",
            "orientation": "landscape",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 15
    assert data["count"] == 1
    assert data["offset"] == 4
    assert data["limit"] == 1
    assert "file_path" not in data["assets"][0]
    sql = str(session.execute.call_args.args[0])
    assert "ORDER BY" in sql
    assert "LIMIT" in sql
    assert "OFFSET" in sql
    assert "LIKE" in sql.upper()
    assert "width >" in sql.lower()
    assert "file_path" not in sql


def test_metadata_detail(browser):
    client, _, _ = browser
    response = client.get("/assets/" + "a" * 64)
    assert response.status_code == 200
    assert response.json()["filename"] == "mountain.jpg"
    assert "file_path" not in response.json()


def test_not_found(browser):
    client, session, _ = browser
    session.execute.return_value.mappings.return_value.one_or_none.return_value = None
    assert client.get("/assets/" + "b" * 64).status_code == 404


@pytest.mark.parametrize(
    "path",
    [
        "/assets/not-a-hash",
        "/assets?limit=0",
        "/assets?limit=101",
        "/assets?offset=-1",
        "/assets?orientation=invalid",
        "/assets?image_format=invalid",
    ],
)
def test_invalid_requests(browser, path):
    client, _, factory = browser
    assert client.get(path).status_code == 422
    factory.assert_not_called()


def test_database_unavailable(browser):
    client, session, _ = browser
    session.scalar.side_effect = SQLAlchemyError("private connection details")
    response = client.get("/assets")
    assert response.status_code == 503
    assert "private" not in response.text
