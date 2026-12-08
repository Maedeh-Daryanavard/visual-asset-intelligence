"""Inference for the pretrained scene-aware IAQA model."""

import hashlib
import time
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from PIL import Image

from visual_asset_intelligence.models.iaqa.architecture import (
    MultiColumnAestheticNet,
)
from visual_asset_intelligence.models.iaqa.config import Config
from visual_asset_intelligence.models.iaqa.preprocessing import (
    build_iaqa_transform,
)
from visual_asset_intelligence.preprocessing.image import (
    load_rgb_image,
)

DEFAULT_CHECKPOINT = Path("weights/iaqa/vit_small_patch14_dinov2_multicol_best.pt")


class IAQAPredictor:
    """Predict overall aesthetics and eleven attributes."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model_name = "scene-aware-vit"
        self._lock = Lock()

        path = Path(checkpoint_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()

        self.model_version = f"sha256-{digest}"

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        self.config = Config.from_checkpoint(checkpoint["cfg"])

        self.model = MultiColumnAestheticNet(self.config)

        self.model.load_state_dict(
            checkpoint["model"],
            strict=True,
        )

        self.calibration = checkpoint["calib"]

        del checkpoint

        self.model.to(self.device)
        self.model.eval()

        self.transform = build_iaqa_transform(self.config.img_size)

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
        scene_index: int,
    ) -> dict:
        """Predict aesthetic scores using a known scene ID."""

        if not 0 <= scene_index < self.config.num_scenes:
            raise ValueError("Invalid scene index.")

        start = time.perf_counter()

        array = np.asarray(image.convert("RGB"))

        x = self.transform(image=array)["image"]
        x = x.unsqueeze(0).to(self.device)

        scenes = torch.tensor(
            [scene_index],
            dtype=torch.long,
            device=self.device,
        )

        views = [x]

        if self.config.use_tta == 2:
            views.append(x.flip(-1))

        scores = []
        attributes = []

        with self._lock:
            try:
                for view in views:
                    score, attr, *_ = self.model(
                        view,
                        scenes,
                    )

                    scores.append(score)
                    attributes.append(attr)
            finally:
                self.model._pooled.clear()

        raw_score = torch.stack(scores).mean(0)

        attribute_scores = torch.stack(attributes).mean(0)[0]

        calibrated_score = float(self.calibration["a"]) * raw_score + float(
            self.calibration["b"]
        )

        result = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "raw_score": float(raw_score.item()),
            "overall_score": float(calibrated_score.item()),
            "attributes": {
                name: float(value.item())
                for name, value in zip(
                    self.config.attr_cols,
                    attribute_scores,
                    strict=True,
                )
            },
            "scene_index": scene_index,
            "tta_views": len(views),
            "inference_time_ms": (time.perf_counter() - start) * 1000,
        }

        return result

    def predict_image(
        self,
        image_path: str | Path,
        scene_index: int,
    ) -> dict:
        """Predict aesthetic scores from an image file."""

        image = load_rgb_image(image_path)

        return self.predict(image, scene_index)
