"""Relational models for explicit user preference profiles."""

from datetime import datetime, timezone
from typing import get_args
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from visual_asset_intelligence.database.models.base import Base
from visual_asset_intelligence.schemas.preferences import AttributeName

VALID_ATTRIBUTES_SQL = ", ".join(f"'{name}'" for name in get_args(AttributeName))


class UserProfileRecord(Base):
    """Store an explicit aesthetic preference profile."""

    __tablename__ = "user_profiles"

    __table_args__ = (
        CheckConstraint(
            "length(trim(name)) > 0",
            name="ck_user_profile_name",
        ),
    )

    profile_id: Mapped[UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid4,
    )

    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    preferences: Mapped[list["AttributePreferenceRecord"]] = relationship(
        back_populates="profile",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="AttributePreferenceRecord.attribute_name",
    )


class AttributePreferenceRecord(Base):
    """Store a desired attribute value and its importance."""

    __tablename__ = "attribute_preferences"

    __table_args__ = (
        UniqueConstraint(
            "profile_id",
            "attribute_name",
            name="uq_profile_attribute",
        ),
        CheckConstraint(
            "target >= 0 AND target <= 1",
            name="ck_preference_target",
        ),
        CheckConstraint(
            "importance >= 0 AND importance <= 1",
            name="ck_preference_importance",
        ),
        CheckConstraint(
            f"attribute_name IN ({VALID_ATTRIBUTES_SQL})",
            name="ck_preference_attribute_name",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    profile_id: Mapped[UUID] = mapped_column(
        ForeignKey(
            "user_profiles.profile_id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    attribute_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    target: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    importance: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    profile: Mapped["UserProfileRecord"] = relationship(
        back_populates="preferences",
    )
