"""Public read projections and contracts, independent of PostgreSQL or model loading."""

from typing import Protocol

from pydantic import ValidationError

from visual_asset_intelligence.generation.metadata_import import (
    caption_budget_status,
    validate_prediction,
)
from visual_asset_intelligence.schemas.visual_metadata import VisualMetadata
from visual_asset_intelligence.schemas.visual_metadata_api import (
    MetadataSourceContext,
    ReviewStatus,
    VisualMetadataDetail,
    VisualMetadataPage,
    VisualMetadataSummary,
)


class StoredEvidenceError(Exception):
    """A stored record cannot be safely projected into the public API."""


class VisualMetadataReader(Protocol):
    """Read boundary used by FastAPI and future retrieval consumers."""

    def asset_exists(self, asset_id: str) -> bool: ...

    def list_predictions(
        self,
        *,
        limit: int,
        offset: int,
        asset_id: str | None = None,
        model_name: str | None = None,
        review_status: ReviewStatus | None = None,
    ) -> VisualMetadataPage: ...

    def get_prediction(self, prediction_id: int) -> VisualMetadataDetail | None: ...


def project_record(
    record,
    filename: str,
    *,
    detailed: bool = False,
) -> VisualMetadataSummary | VisualMetadataDetail:
    """Verify identity and raw evidence before constructing public fields."""
    try:
        metadata = VisualMetadata.model_validate(record.payload)
        validate_prediction(metadata)
        provenance = metadata.caption_response.provenance
        expected = (
            metadata.asset_id,
            provenance.provider,
            provenance.model,
            metadata.model_revision,
            metadata.prompt_version,
            metadata.schema_version,
            metadata.caption,
            caption_budget_status(metadata),
        )
        actual = (
            record.asset_id,
            record.provider,
            record.model_name,
            record.model_revision,
            record.prompt_version,
            record.schema_version,
            record.caption,
            record.caption_budget_status,
        )
        if actual != expected:
            raise StoredEvidenceError(
                "Stored prediction identity does not match evidence."
            )
        summary = VisualMetadataSummary(
            prediction_id=record.id,
            asset_id=metadata.asset_id,
            filename=filename,
            provider=provenance.provider,
            model_name=provenance.model,
            model_revision=metadata.model_revision,
            prompt_version=metadata.prompt_version,
            schema_version=metadata.schema_version,
            caption=metadata.caption,
            caption_budget_status=record.caption_budget_status,
            generated_scene_label=metadata.scene_label,
            scene_format_status=metadata.scene_status,
            generated_objects=metadata.objects,
            objects_format_status=metadata.objects_status,
            review_status=record.review_status,
            created_at=record.created_at,
        )
        if detailed:
            return VisualMetadataDetail(
                **summary.model_dump(),
                raw_evidence=metadata,
                source_context=MetadataSourceContext.model_validate(
                    record.source_context
                ),
            )
        return summary
    except (ValidationError, ValueError, TypeError) as exc:
        raise StoredEvidenceError("Stored visual metadata is invalid.") from exc
