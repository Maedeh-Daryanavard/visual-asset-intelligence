"""Read-only API contracts for generated visual observations."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from visual_asset_intelligence.schemas.visual_metadata import (
    AssetId,
    FieldStatus,
    ObjectTerm,
    SceneLabel,
    VisualMetadata,
)

ReviewStatus = Literal["unreviewed", "approved", "rejected"]
CaptionBudgetStatus = Literal["below_limit", "limit_reached", "unknown"]


class VisualMetadataSummary(BaseModel):
    """Generated evidence, not an authoritative image annotation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prediction_id: int = Field(gt=0)
    asset_id: AssetId
    filename: str
    evidence_kind: Literal["generated_observation"] = "generated_observation"
    provider: str
    model_name: str
    model_revision: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]
    prompt_version: str
    schema_version: str
    caption: str = Field(min_length=1, max_length=4096)
    caption_budget_status: CaptionBudgetStatus
    generated_scene_label: SceneLabel | None
    scene_format_status: FieldStatus
    generated_objects: tuple[ObjectTerm, ...]
    objects_format_status: FieldStatus
    review_status: ReviewStatus
    created_at: datetime


class VisualMetadataPage(BaseModel):
    """A stable, bounded page of prediction records (not distinct images)."""

    total: int = Field(ge=0)
    count: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
    predictions: list[VisualMetadataSummary]


class MetadataSourceContext(BaseModel):
    """Whitelisted execution provenance; never exposes image paths or settings."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    manifest_sha256: AssetId | None = None
    split: Literal["train", "validation", "test"] | None = None
    selection_mode: Literal["incremental"] | None = None
    device: Literal["cpu"] | None = None
    dtype: Literal["float32"] | None = None
    threads: int | None = Field(default=None, ge=1, le=8)
    processor_longest_edge: int | None = Field(default=None, gt=0)
    torch_version: str | None = Field(default=None, max_length=100)
    transformers_version: str | None = Field(default=None, max_length=100)


class VisualMetadataDetail(VisualMetadataSummary):
    """Raw model outputs with token counts, timing and provenance."""

    raw_evidence: VisualMetadata
    source_context: MetadataSourceContext
