"""Offline inference for the verified hybrid ANN-SNN deployment checkpoint."""

import hashlib
import re
import time
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from visual_asset_intelligence.models.hybrid_student.architecture import HybridStudent
from visual_asset_intelligence.models.hybrid_student.config import (
    ATTRIBUTE_SCALES,
    EXPECTED_PARAMETERS,
    MODEL_NAME,
    StudentConfig,
)
from visual_asset_intelligence.models.iaqa.preprocessing import build_iaqa_transform
from visual_asset_intelligence.preprocessing.image import load_rgb_image

DEFAULT_CHECKPOINT = Path("weights/iaqa/student/deploy_hybrid_snn.pt")


def validate_state(model: HybridStudent, state) -> None:
    """Do not silently cast tensors, discard adapters, or accept invalid buffers."""
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError("Student checkpoint state dictionary keys differ.")
    for name, tensor in state.items():
        template = expected[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != template.shape
            or tensor.dtype != template.dtype
            or tensor.layout != torch.strided
        ):
            raise ValueError(f"Unexpected student tensor: {name}.")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite student tensor: {name}.")
    if not torch.equal(state["is01"], expected["is01"]):
        raise ValueError("Student attribute decoding mask differs.")
    if state["score_sd"].item() <= 0:
        raise ValueError("Student score standard deviation must be positive.")


class HybridStudentPredictor:
    """CPU deployment adapter with the existing IAQA predictor result contract."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        *,
        expected_sha256: str | None = None,
    ):
        self.device = torch.device("cpu")
        self.model_name = MODEL_NAME
        self._lock = Lock()
        path = Path(checkpoint_path)
        if expected_sha256 is not None and not re.fullmatch(
            r"[a-f0-9]{64}", expected_sha256
        ):
            raise ValueError("Expected a lowercase SHA256 digest.")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError("Student checkpoint SHA256 mismatch.")
            stream.seek(0)
            checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
        self.model_version = f"sha256-{digest}"
        self.config = StudentConfig.from_checkpoint(checkpoint)
        self.model = HybridStudent(self.config)
        validate_state(self.model, checkpoint["model"])
        self.model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
        self.model.eval().requires_grad_(False)
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        if self.parameter_count != EXPECTED_PARAMETERS:
            raise ValueError("Unexpected student deployment parameter count.")
        self.transform = build_iaqa_transform(self.config.teacher_size)

    def _prepare(self, image: Image.Image) -> torch.Tensor:
        # The training notebook normalized the padded teacher-sized image first,
        # then downsampled the normalized tensor, not the original RGB image.
        x = self.transform(image=np.asarray(image.convert("RGB")))["image"]
        return F.interpolate(
            x.unsqueeze(0),
            size=(self.config.student_size, self.config.student_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

    @torch.inference_mode()
    def predict(self, image: Image.Image, scene_index: int) -> dict:
        if (
            type(scene_index) is not int
            or not 0 <= scene_index < self.config.num_scenes
        ):
            raise ValueError("Invalid scene index.")
        start = time.perf_counter()
        x = self._prepare(image)
        scenes = torch.tensor([scene_index], dtype=torch.long)
        # Each forward independently initializes both membrane states.
        with self._lock:
            views = [self.model(x, scenes), self.model(x.flip(-1), scenes)]
        output = torch.stack(views).mean(0)[0]
        if output.shape != (12,) or not torch.isfinite(output).all().item():
            raise ValueError("Invalid student predictions.")
        values = output.tolist()
        attributes = dict(zip(self.config.attributes, values[1:], strict=True))
        for name, value in attributes.items():
            lower = 0 if ATTRIBUTE_SCALES[name] == "0-1" else -1
            if not lower <= value <= 1:
                raise ValueError(f"Student attribute outside native range: {name}.")
        # No teacher calibration, sigmoid, or clipping on the learned score.
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "raw_score": values[0],
            "overall_score": values[0],
            "attributes": attributes,
            "scene_index": scene_index,
            "tta_views": self.config.tta_views,
            "time_steps": self.config.time_steps,
            "inference_time_ms": (time.perf_counter() - start) * 1000,
        }

    def predict_image(self, image_path: str | Path, scene_index: int) -> dict:
        return self.predict(load_rgb_image(image_path), scene_index)
