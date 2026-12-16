"""Database operations for aesthetic predictions."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from visual_asset_intelligence.database.models import (
    AestheticPredictionRecord,
    AttributePredictionRecord,
)
from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
)


class AestheticRepository:
    """Manage aesthetic prediction records."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save(
        self,
        prediction: AestheticPrediction,
    ) -> AestheticPredictionRecord:
        """Store an aesthetic prediction and its attributes."""

        if prediction.asset_id is None:
            raise ValueError("An indexed asset ID is required.")

        names = [attribute.name for attribute in prediction.attributes]

        if len(set(names)) != len(names):
            raise ValueError("Attribute names must be unique.")

        record = AestheticPredictionRecord(
            asset_id=prediction.asset_id,
            model_name=prediction.model_name,
            model_version=prediction.model_version,
            overall_score=prediction.overall_score,
            scene_label=prediction.scene.label,
            scene_class_index=prediction.scene.class_index,
            scene_confidence=prediction.scene.confidence,
            inference_time_ms=prediction.inference_time_ms,
            predicted_at=prediction.predicted_at,
        )

        record.attributes = [
            AttributePredictionRecord(
                attribute_name=attribute.name,
                score=attribute.score,
            )
            for attribute in prediction.attributes
        ]

        self.session.add(record)
        self.session.flush()

        return record

    def get_latest(
        self,
        asset_id: str,
        model_name: str,
        model_version: str,
    ) -> AestheticPredictionRecord | None:
        """Retrieve the latest prediction for a model."""

        statement = (
            select(AestheticPredictionRecord)
            .where(
                AestheticPredictionRecord.asset_id == asset_id,
                AestheticPredictionRecord.model_name == model_name,
                AestheticPredictionRecord.model_version == model_version,
            )
            .order_by(
                AestheticPredictionRecord.predicted_at.desc(),
                AestheticPredictionRecord.id.desc(),
            )
            .limit(1)
        )

        return self.session.scalar(statement)

    def get_latest_batch(
        self,
        asset_ids: list[str],
        model_name: str,
        model_version: str,
        *,
        include_attributes: bool = False,
    ) -> dict[str, AestheticPredictionRecord]:
        """Retrieve the latest matching prediction per asset."""

        if not asset_ids:
            return {}

        unique_ids = list(dict.fromkeys(asset_ids))

        ranked_predictions = (
            select(
                AestheticPredictionRecord.id.label("prediction_id"),
                func.row_number()
                .over(
                    partition_by=AestheticPredictionRecord.asset_id,
                    order_by=(
                        AestheticPredictionRecord.predicted_at.desc(),
                        AestheticPredictionRecord.id.desc(),
                    ),
                )
                .label("row_number"),
            )
            .where(
                AestheticPredictionRecord.asset_id.in_(unique_ids),
                AestheticPredictionRecord.model_name == model_name,
                AestheticPredictionRecord.model_version == model_version,
            )
            .subquery()
        )

        statement = (
            select(AestheticPredictionRecord)
            .join(
                ranked_predictions,
                AestheticPredictionRecord.id == ranked_predictions.c.prediction_id,
            )
            .where(ranked_predictions.c.row_number == 1)
        )

        if include_attributes:
            statement = statement.options(
                selectinload(AestheticPredictionRecord.attributes)
            )

        records = self.session.scalars(statement).all()

        return {record.asset_id: record for record in records}
