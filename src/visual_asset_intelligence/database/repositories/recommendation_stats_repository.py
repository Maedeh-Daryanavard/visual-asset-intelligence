"""Read-only PostgreSQL statistics for recommendations."""

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session


@dataclass(frozen=True)
class ModelPredictionStatistics:
    """Prediction counts for one model version."""

    model_name: str
    model_version: str
    predicted_assets: int
    prediction_count: int


@dataclass(frozen=True)
class DatabaseRecommendationStatistics:
    """Aggregated relational database statistics."""

    total_assets: int
    aesthetic_predictions: int
    predicted_assets: int
    attribute_predictions: int
    models: tuple[ModelPredictionStatistics, ...]


class RecommendationStatsRepository:
    """Retrieve recommendation statistics without database writes."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_statistics(
        self,
    ) -> DatabaseRecommendationStatistics:
        """Retrieve database counts and model availability."""

        counts = (
            self.session.execute(
                text(
                    """
                SELECT
                    (
                        SELECT COUNT(*)
                        FROM assets
                    ) AS total_assets,
                    (
                        SELECT COUNT(*)
                        FROM aesthetic_predictions
                    ) AS aesthetic_predictions,
                    (
                        SELECT COUNT(DISTINCT asset_id)
                        FROM aesthetic_predictions
                    ) AS predicted_assets,
                    (
                        SELECT COUNT(*)
                        FROM attribute_predictions
                    ) AS attribute_predictions
                """
                )
            )
            .mappings()
            .one()
        )

        model_rows = (
            self.session.execute(
                text(
                    """
                SELECT
                    model_name,
                    model_version,
                    COUNT(DISTINCT asset_id) AS predicted_assets,
                    COUNT(*) AS prediction_count
                FROM aesthetic_predictions
                GROUP BY model_name, model_version
                ORDER BY model_name, model_version
                """
                )
            )
            .mappings()
            .all()
        )

        models = tuple(
            ModelPredictionStatistics(
                model_name=row["model_name"],
                model_version=row["model_version"],
                predicted_assets=int(row["predicted_assets"]),
                prediction_count=int(row["prediction_count"]),
            )
            for row in model_rows
        )

        return DatabaseRecommendationStatistics(
            total_assets=int(counts["total_assets"]),
            aesthetic_predictions=int(counts["aesthetic_predictions"]),
            predicted_assets=int(counts["predicted_assets"]),
            attribute_predictions=int(counts["attribute_predictions"]),
            models=models,
        )
