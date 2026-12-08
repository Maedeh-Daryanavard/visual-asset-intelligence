"""Relational model for visual asset metadata."""

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from visual_asset_intelligence.database.models.base import Base


class Asset(Base):
    """Metadata for an ingested visual asset."""

    __tablename__ = "assets"

    __table_args__ = (
        CheckConstraint("width > 0"),
        CheckConstraint("height > 0"),
        CheckConstraint("file_size_bytes > 0"),
        CheckConstraint("aspect_ratio > 0"),
    )

    asset_id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
    )

    filename: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
    )

    file_path: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    file_size_bytes: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    width: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    height: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    image_format: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    color_mode: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    aspect_ratio: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
