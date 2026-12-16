"""PostgreSQL integration tests for preference profiles."""

import os
from uuid import uuid4

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")

from sqlalchemy import func, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from visual_asset_intelligence.core.config import (  # noqa: E402
    get_settings,
)
from visual_asset_intelligence.database.models.preference import (  # noqa: E402
    AttributePreferenceRecord,
)
from visual_asset_intelligence.database.repositories.preference_repository import (  # noqa: E402
    PreferenceRepository,
)
from visual_asset_intelligence.database.session import (  # noqa: E402
    get_engine,
)
from visual_asset_intelligence.schemas.preferences import (  # noqa: E402
    AttributePreference,
    PreferenceProfile,
)

pytestmark = pytest.mark.skipif(
    os.getenv("VAI_RUN_DB_TESTS") != "1",
    reason="PostgreSQL integration tests are disabled.",
)


@pytest.fixture
def repository():
    settings = get_settings()

    assert settings.db_name == "visual_asset_intelligence_test"

    engine = get_engine()

    with engine.connect() as connection:
        transaction = connection.begin()

        try:
            with Session(
                bind=connection,
                expire_on_commit=False,
            ) as session:
                yield PreferenceRepository(session)

        finally:
            transaction.rollback()


def make_profile(name="Test profile"):
    return PreferenceProfile(
        name=name,
        preferences=[
            AttributePreference(
                attribute_name="Light",
                target=0.8,
                importance=1.0,
            ),
            AttributePreference(
                attribute_name="Symmetry",
                target=0.9,
                importance=0.5,
            ),
        ],
    )


def test_create_profile(repository):
    result = repository.create(make_profile())

    assert result.profile_id is not None
    assert result.name == "Test profile"
    assert len(result.preferences) == 2


def test_get_profile(repository):
    created = repository.create(make_profile())

    result = repository.get(created.profile_id)

    assert result == created


def test_unknown_profile(repository):
    assert repository.get(uuid4()) is None


def test_profile_count(repository):
    before = repository.count()

    repository.create(make_profile())

    assert repository.count() == before + 1


def test_list_profiles(repository):
    created = repository.create(make_profile())

    results = repository.list_profiles()

    assert created.profile_id in {item.profile_id for item in results}


def test_pagination(repository):
    repository.create(make_profile("Profile A"))
    repository.create(make_profile("Profile B"))

    first = repository.list_profiles(limit=1)
    second = repository.list_profiles(limit=1, offset=1)

    assert len(first) == 1
    assert len(second) == 1
    assert first[0].profile_id != second[0].profile_id


def test_update_profile(repository):
    created = repository.create(make_profile())

    updated = repository.update(
        created.profile_id,
        PreferenceProfile(
            name="Updated profile",
            preferences=[
                AttributePreference(
                    attribute_name="Light",
                    target=0.3,
                )
            ],
        ),
    )

    assert updated.profile_id == created.profile_id
    assert updated.name == "Updated profile"
    assert len(updated.preferences) == 1
    assert updated.preferences[0].target == 0.3
    assert updated.created_at == created.created_at
    assert updated.updated_at >= created.updated_at

    assert repository.get(created.profile_id) == updated


def test_update_unknown_profile(repository):
    result = repository.update(
        uuid4(),
        make_profile(),
    )

    assert result is None


def test_delete_profile(repository):
    created = repository.create(make_profile())

    assert repository.delete(created.profile_id) is True
    assert repository.get(created.profile_id) is None


def test_delete_unknown_profile(repository):
    assert repository.delete(uuid4()) is False


def test_cascade_delete(repository):
    created = repository.create(make_profile())

    repository.delete(created.profile_id)

    statement = (
        select(func.count())
        .select_from(AttributePreferenceRecord)
        .where(AttributePreferenceRecord.profile_id == created.profile_id)
    )

    assert repository.session.scalar(statement) == 0


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101],
)
def test_invalid_pagination_limit(repository, limit):
    with pytest.raises(ValueError):
        repository.list_profiles(limit=limit)


def test_invalid_pagination_offset(repository):
    with pytest.raises(ValueError):
        repository.list_profiles(offset=-1)
