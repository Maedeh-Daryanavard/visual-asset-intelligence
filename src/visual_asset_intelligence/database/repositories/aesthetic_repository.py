"""Database operations for aesthetic predictions."""

from sqlalchemy import select
from sqlalchemy.orm import Session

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
