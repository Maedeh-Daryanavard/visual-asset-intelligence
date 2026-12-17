"""Add versioned generated visual metadata predictions.

Revision ID: 5be621ca20ad
Revises: 8aa26cc96b8d
"""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "5be621ca20ad"
down_revision = "8aa26cc96b8d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "visual_metadata_predictions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("asset_id", sa.String(64), nullable=False),
        sa.Column("provider", sa.String(64), nullable=False),
        sa.Column("model_name", sa.String(255), nullable=False),
        sa.Column("model_revision", sa.String(40), nullable=False),
        sa.Column("prompt_version", sa.String(64), nullable=False),
        sa.Column("schema_version", sa.String(16), nullable=False),
        sa.Column("caption", sa.Text(), nullable=False),
        sa.Column("caption_budget_status", sa.String(16), nullable=False),
        sa.Column("review_status", sa.String(16), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("source_context", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["asset_id"], ["assets.asset_id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "asset_id",
            "provider",
            "model_name",
            "model_revision",
            "prompt_version",
            "schema_version",
            name="uq_visual_metadata_identity",
        ),
        sa.CheckConstraint("length(trim(caption)) > 0", name="ck_vlm_caption"),
        sa.CheckConstraint(
            "caption_budget_status IN ('below_limit', 'limit_reached', 'unknown')",
            name="ck_vlm_caption_budget",
        ),
        sa.CheckConstraint(
            "review_status IN ('unreviewed', 'approved', 'rejected')",
            name="ck_vlm_review_status",
        ),
    )


def downgrade() -> None:
    op.drop_table("visual_metadata_predictions")
