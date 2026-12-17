"""Store generated metadata atomically without overwriting existing evidence."""

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from visual_asset_intelligence.database.models import Asset, VisualMetadataRecord
from visual_asset_intelligence.generation.metadata_import import (
    MetadataBatch,
    caption_budget_status,
    evidence_identity,
    validate_prediction,
)
from visual_asset_intelligence.generation.smolvlm import (
    PROVIDER_NAME,
    get_model_revision,
)
from visual_asset_intelligence.generation.visual_metadata import PROMPT_VERSION
from visual_asset_intelligence.schemas.visual_metadata import VisualMetadata


class VisualMetadataRepository:
    """Persistence without implicit commits or changes to other prediction tables."""

    def __init__(self, session: Session):
        self.session = session

    def catalog_asset_ids(self, asset_ids: set[str]) -> set[str]:
        """Return requested IDs that already exist in the relational catalog."""
        if not asset_ids:
            return set()
        return set(
            self.session.scalars(
                select(Asset.asset_id).where(Asset.asset_id.in_(asset_ids))
            )
        )

    def covered_asset_ids(self, asset_ids: set[str], model_name: str) -> set[str]:
        """Look up current-protocol evidence without loading JSONB or model weights.

        Reviewed or rejected rows are also covered: re-extraction must not reset
        review status or replace existing evidence under the same identity.
        """
        revision = get_model_revision(model_name)
        if not asset_ids:
            return set()
        record = VisualMetadataRecord
        return set(
            self.session.scalars(
                select(record.asset_id).where(
                    record.asset_id.in_(asset_ids),
                    record.provider == PROVIDER_NAME,
                    record.model_name == model_name,
                    record.model_revision == revision,
                    record.prompt_version == PROMPT_VERSION,
                    record.schema_version == "1.1",
                )
            )
        )

    def save_batch(self, batch: MetadataBatch) -> dict[str, int]:
        """All-or-nothing through a savepoint; caller owns the outer transaction."""
        records = [
            VisualMetadata.model_validate(record.model_dump(mode="json"))
            for record in batch.records
        ]
        if not records:
            raise ValueError("Empty metadata batch.")
        ids = {record.asset_id for record in records}
        if len(ids) != len(records):
            raise ValueError("Duplicate assets in metadata batch.")
        for record in records:
            validate_prediction(record)
        with self.session.begin_nested():
            present = self.catalog_asset_ids(ids)
            if ids != present:
                raise ValueError(f"Missing catalog assets: {len(ids - present)}")
            inserted = sum(self._save_one(record, batch.context) for record in records)
        return {"inserted": inserted, "unchanged": len(records) - inserted}

    def _save_one(self, metadata: VisualMetadata, context: dict) -> bool:
        provenance = metadata.caption_response.provenance
        identity = {
            "asset_id": metadata.asset_id,
            "provider": provenance.provider,
            "model_name": provenance.model,
            "model_revision": metadata.model_revision,
            "prompt_version": metadata.prompt_version,
            "schema_version": metadata.schema_version,
        }
        payload = metadata.model_dump(mode="json")
        statement = (
            insert(VisualMetadataRecord)
            .values(
                **identity,
                caption=metadata.caption,
                caption_budget_status=caption_budget_status(metadata),
                review_status="unreviewed",
                payload=payload,
                source_context=context,
            )
            .on_conflict_do_nothing(constraint="uq_visual_metadata_identity")
            .returning(VisualMetadataRecord.id)
        )
        if self.session.execute(statement).scalar_one_or_none() is not None:
            return True
        existing = self.session.scalars(
            select(VisualMetadataRecord).filter_by(**identity)
        ).one()
        if evidence_identity(existing.payload) != evidence_identity(payload):
            raise ValueError("Conflicting visual metadata for an existing identity.")
        return False
