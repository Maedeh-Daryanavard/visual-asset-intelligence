"""Relational metadata for indexed visual embeddings."""

from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from visual_asset_intelligence.database.models.base import Base


class EmbeddingRecord(Base):
    """Track embeddings stored in a vector database."""

    __tablename__ = "embedding_records"

    __table_args__ = (
        UniqueConstraint(
            "asset_id",
            "model_name",
            "model_version",
            "collection_name",
            name="uq_asset_embedding",
        ),
        CheckConstraint("vector_dim > 0"),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    asset_id: Mapped[str] = mapped_column(
        ForeignKey(
            "assets.asset_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    model_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    model_version: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    collection_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    vector_dim: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
