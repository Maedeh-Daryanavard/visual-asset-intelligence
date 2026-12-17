"""Read-only queries for persisted VLM observations."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from visual_asset_intelligence.database.models import Asset, VisualMetadataRecord
from visual_asset_intelligence.schemas.visual_metadata_api import (
    ReviewStatus,
    VisualMetadataDetail,
    VisualMetadataPage,
)
from visual_asset_intelligence.services.visual_metadata_query import project_record


class PostgresVisualMetadataReader:
    def __init__(self, session: Session):
        self.session = session

    def asset_exists(self, asset_id: str) -> bool:
        return (
            self.session.scalar(
                select(Asset.asset_id).where(Asset.asset_id == asset_id)
            )
            is not None
        )

    def list_predictions(
        self,
        *,
        limit: int,
        offset: int,
        asset_id: str | None = None,
        model_name: str | None = None,
        review_status: ReviewStatus | None = None,
    ) -> VisualMetadataPage:
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Invalid pagination.")
        record = VisualMetadataRecord
        conditions = []
        if asset_id is not None:
            conditions.append(record.asset_id == asset_id)
        if model_name is not None:
            conditions.append(record.model_name == model_name)
        if review_status is not None:
            conditions.append(record.review_status == review_status)
        total = self.session.scalar(
            select(func.count()).select_from(record).where(*conditions)
        )
        rows = self.session.execute(
            select(record, Asset.filename)
            .join(Asset, Asset.asset_id == record.asset_id)
            .where(*conditions)
            .order_by(record.asset_id, record.id)
            .offset(offset)
            .limit(limit)
        ).all()
        predictions = [project_record(row, filename) for row, filename in rows]
        return VisualMetadataPage(
            total=int(total or 0),
            count=len(predictions),
            limit=limit,
            offset=offset,
            predictions=predictions,
        )

    def get_prediction(self, prediction_id: int) -> VisualMetadataDetail | None:
        record = VisualMetadataRecord
        result = self.session.execute(
            select(record, Asset.filename)
            .join(Asset, Asset.asset_id == record.asset_id)
            .where(record.id == prediction_id)
        ).one_or_none()
        if result is None:
            return None
        row, filename = result
        detail = project_record(row, filename, detailed=True)
        assert isinstance(detail, VisualMetadataDetail)
        return detail
