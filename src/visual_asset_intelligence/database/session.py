"""SQLAlchemy engine and database session management."""

from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from visual_asset_intelligence.core.config import get_settings


@lru_cache
def get_engine() -> Engine:
    """Create the database engine lazily."""

    settings = get_settings()

    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )


def create_session() -> Session:
    """Create a new database session."""

    return Session(
        bind=get_engine(),
        expire_on_commit=False,
    )
