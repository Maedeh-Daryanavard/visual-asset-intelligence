"""Persistent, explicitly unverified observations from visual language models."""

from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from visual_asset_intelligence.database.models.base import Base


class VisualMetadataRecord(Base):
    """Versioned generated evidence; never a replacement for IAQA or scene labels."""

    __tablename__ = "visual_metadata_predictions"
    __table_args__ = (
        UniqueConstraint(
            "asset_id",
            "provider",
            "model_name",
            "model_revision",
            "prompt_version",
            "schema_version",
            name="uq_visual_metadata_identity",
        ),
        CheckConstraint("length(trim(caption)) > 0", name="ck_vlm_caption"),
        CheckConstraint(
            "caption_budget_status IN ('below_limit', 'limit_reached', 'unknown')",
            name="ck_vlm_caption_budget",
        ),
        CheckConstraint(
            "review_status IN ('unreviewed', 'approved', 'rejected')",
            name="ck_vlm_review_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    asset_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("assets.asset_id", ondelete="CASCADE"), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_revision: Mapped[str] = mapped_column(String(40), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False)
    caption: Mapped[str] = mapped_column(Text, nullable=False)
    caption_budget_status: Mapped[str] = mapped_column(String(16), nullable=False)
    review_status: Mapped[str] = mapped_column(String(16), nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    source_context: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
