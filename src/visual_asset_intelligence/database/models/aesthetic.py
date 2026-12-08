"""Relational models for aesthetic quality predictions."""

from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from visual_asset_intelligence.database.models.base import Base


class AestheticPredictionRecord(Base):
    """Store an aesthetic model prediction."""

    __tablename__ = "aesthetic_predictions"

    __table_args__ = (
        CheckConstraint("inference_time_ms >= 0"),
        CheckConstraint("scene_class_index >= 0"),
        CheckConstraint("scene_confidence >= 0 AND scene_confidence <= 1"),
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

    overall_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    scene_label: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    scene_class_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    scene_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    inference_time_ms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    attributes: Mapped[list["AttributePredictionRecord"]] = relationship(
        back_populates="prediction",
        cascade="all, delete-orphan",
    )


class AttributePredictionRecord(Base):
    """Store an individual aesthetic attribute prediction."""

    __tablename__ = "attribute_predictions"

    __table_args__ = (
        UniqueConstraint(
            "prediction_id",
            "attribute_name",
            name="uq_prediction_attribute",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    prediction_id: Mapped[int] = mapped_column(
        ForeignKey(
            "aesthetic_predictions.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    attribute_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    prediction: Mapped["AestheticPredictionRecord"] = relationship(
        back_populates="attributes"
    )
