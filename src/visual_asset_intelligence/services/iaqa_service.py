"""End-to-end scene-aware aesthetic prediction service."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from visual_asset_intelligence.ingestion.hashing import (
    calculate_sha256,
)
from visual_asset_intelligence.preprocessing.image import (
    load_rgb_image,
)
from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)

if TYPE_CHECKING:
    from visual_asset_intelligence.models.hybrid_student.predictor import (
        HybridStudentPredictor,
    )
    from visual_asset_intelligence.models.iaqa.predictor import IAQAPredictor
    from visual_asset_intelligence.models.scene.classifier import SceneClassifier


class IAQAService:
    """Combine scene classification and aesthetic assessment."""

    def __init__(
        self,
        scene_classifier: SceneClassifier,
        predictor: IAQAPredictor | HybridStudentPredictor,
    ) -> None:
        self.scene_classifier = scene_classifier
        self.predictor = predictor

    def predict_image(
        self,
        image_path: str | Path,
    ) -> AestheticPrediction:
        """Run the complete scene-aware inference pipeline."""

        start = time.perf_counter()

        image = load_rgb_image(image_path)

        asset_id = calculate_sha256(image_path)

        scene = self.scene_classifier.predict(image)

        result = self.predictor.predict(
            image=image,
            scene_index=scene["class_index"],
        )

        return AestheticPrediction(
            asset_id=asset_id,
            model_name=result["model_name"],
            model_version=result["model_version"],
            overall_score=result["overall_score"],
            attributes=[
                AttributePrediction(
                    name=name,
                    score=score,
                )
                for name, score in result["attributes"].items()
            ],
            scene=ScenePrediction(
                label=scene["label"],
                class_index=scene["class_index"],
                confidence=scene["confidence"],
            ),
            inference_time_ms=(time.perf_counter() - start) * 1000,
        )
