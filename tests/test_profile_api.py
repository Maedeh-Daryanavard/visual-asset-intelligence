"""Automated tests for the preference profile REST API."""

from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402

from visual_asset_intelligence.api import profiles  # noqa: E402
from visual_asset_intelligence.schemas.preferences import (  # noqa: E402
    StoredPreferenceProfile,
)

PROFILE_ID = uuid4()

PAYLOAD = {
    "name": "Color-focused photographer",
    "preferences": [
        {
            "attribute_name": "ColorHarmony",
            "target": 0.9,
            "importance": 1.0,
        }
    ],
}


@pytest.fixture
def api():
    """Create an isolated API with mocked persistence."""

    app = FastAPI()
    app.include_router(profiles.router)

    with TestClient(app) as client:
        yield client


@pytest.fixture
def persistence(monkeypatch):
    """Mock the repository and database session."""

    repository = MagicMock()
    session = MagicMock()

    session_factory = MagicMock()
    session_factory.return_value.__enter__.return_value = session

    monkeypatch.setattr(
        profiles,
        "create_session",
        session_factory,
    )

    monkeypatch.setattr(
        profiles,
        "PreferenceRepository",
        MagicMock(return_value=repository),
    )

    return repository, session


@pytest.fixture
def stored_profile():
    """Return a valid stored profile."""

    now = datetime.now(timezone.utc)

    return StoredPreferenceProfile(
        **PAYLOAD,
        profile_id=PROFILE_ID,
        created_at=now,
        updated_at=now,
    )


def test_create_profile(api, persistence, stored_profile):
    repository, session = persistence
    repository.create.return_value = stored_profile

    response = api.post("/profiles", json=PAYLOAD)

    assert response.status_code == 201
    assert response.json()["profile_id"] == str(PROFILE_ID)

    repository.create.assert_called_once()
    session.commit.assert_called_once()


def test_get_profile(api, persistence, stored_profile):
    repository, session = persistence
    repository.get.return_value = stored_profile

    response = api.get(f"/profiles/{PROFILE_ID}")

    assert response.status_code == 200
    assert response.json()["name"] == PAYLOAD["name"]

    repository.get.assert_called_once_with(PROFILE_ID)
    session.commit.assert_not_called()


def test_list_profiles(api, persistence, stored_profile):
    repository, session = persistence

    repository.list_profiles.return_value = [stored_profile]
    repository.count.return_value = 1

    response = api.get("/profiles?limit=10&offset=0")

    assert response.status_code == 200

    result = response.json()

    assert result["total"] == 1
    assert result["count"] == 1
    assert result["limit"] == 10
    assert result["offset"] == 0

    repository.list_profiles.assert_called_once_with(
        limit=10,
        offset=0,
    )

    session.commit.assert_not_called()


def test_empty_profile_list(api, persistence):
    repository, _ = persistence

    repository.list_profiles.return_value = []
    repository.count.return_value = 0

    response = api.get("/profiles")

    assert response.status_code == 200
    assert response.json()["profiles"] == []
    assert response.json()["total"] == 0


def test_update_profile(api, persistence, stored_profile):
    repository, session = persistence

    repository.update.return_value = stored_profile

    response = api.put(
        f"/profiles/{PROFILE_ID}",
        json=PAYLOAD,
    )

    assert response.status_code == 200
    assert response.json()["profile_id"] == str(PROFILE_ID)

    repository.update.assert_called_once()
    session.commit.assert_called_once()


def test_delete_profile(api, persistence):
    repository, session = persistence

    repository.delete.return_value = True

    response = api.delete(f"/profiles/{PROFILE_ID}")

    assert response.status_code == 204
    assert response.content == b""

    repository.delete.assert_called_once_with(PROFILE_ID)
    session.commit.assert_called_once()


@pytest.mark.parametrize(
    "method",
    ["GET", "PUT", "DELETE"],
)
def test_unknown_profile(api, persistence, method):
    repository, session = persistence

    repository.get.return_value = None
    repository.update.return_value = None
    repository.delete.return_value = False

    kwargs = {"json": PAYLOAD} if method == "PUT" else {}

    response = api.request(
        method,
        f"/profiles/{PROFILE_ID}",
        **kwargs,
    )

    assert response.status_code == 404
    session.commit.assert_not_called()


@pytest.mark.parametrize(
    "method",
    ["GET", "PUT", "DELETE"],
)
def test_invalid_uuid(api, persistence, method):
    kwargs = {"json": PAYLOAD} if method == "PUT" else {}

    response = api.request(
        method,
        "/profiles/invalid-uuid",
        **kwargs,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "query",
    ["limit=0", "limit=101", "offset=-1"],
)
def test_invalid_pagination(api, persistence, query):
    response = api.get(f"/profiles?{query}")

    assert response.status_code == 422


@pytest.mark.parametrize(
    "preferences",
    [
        [],
        [{"attribute_name": "UnknownAttribute"}],
        [{"attribute_name": "Light", "target": 1.5}],
        [{"attribute_name": "Light", "importance": -0.5}],
        [{"attribute_name": "Light", "importance": 0.0}],
        [
            {"attribute_name": "Light"},
            {"attribute_name": "Light"},
        ],
    ],
)
def test_invalid_profile_payload(api, persistence, preferences):
    repository, session = persistence

    response = api.post(
        "/profiles",
        json={
            "name": "Invalid profile",
            "preferences": preferences,
        },
    )

    assert response.status_code == 422

    repository.create.assert_not_called()
    session.commit.assert_not_called()


@pytest.mark.parametrize(
    "method,path,operation",
    [
        ("POST", "/profiles", "create"),
        ("GET", "/profiles", "list_profiles"),
        ("GET", f"/profiles/{PROFILE_ID}", "get"),
        ("PUT", f"/profiles/{PROFILE_ID}", "update"),
        ("DELETE", f"/profiles/{PROFILE_ID}", "delete"),
    ],
)
def test_database_unavailable(
    api,
    persistence,
    method,
    path,
    operation,
):
    repository, session = persistence

    getattr(repository, operation).side_effect = OperationalError(
        "Database operation",
        {},
        Exception("Connection unavailable"),
    )

    kwargs = {"json": PAYLOAD} if method in {"POST", "PUT"} else {}

    response = api.request(method, path, **kwargs)

    assert response.status_code == 503
    session.commit.assert_not_called()


def test_commit_failure(api, persistence, stored_profile):
    repository, session = persistence

    repository.create.return_value = stored_profile

    session.commit.side_effect = OperationalError(
        "COMMIT",
        {},
        Exception("Commit failed"),
    )

    response = api.post("/profiles", json=PAYLOAD)

    assert response.status_code == 503
