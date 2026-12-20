"""Lazy, read-only visual explanations of catalog IAQA predictions."""

import base64
import hashlib
import importlib.util
import math
import os
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES
from visual_asset_intelligence.models.scene.labels import SCENE_TO_INDEX
from visual_asset_intelligence.schemas.visual_xai import (
    MAX_SOURCE_BYTES,
    MAX_SOURCE_PIXELS,
    PARITY_TOLERANCE,
    PREVIEW_EDGE,
    VisualLimeConfig,
    VisualLimeRequest,
    VisualLimeResult,
)

TARGETS = ("overall_score", *ATTRIBUTES)
ALLOWED_ROOT = Path("data/raw/images")
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
VISUAL_DEPENDENCIES = (
    "numpy",
    "skimage",
    "torch",
    "torchvision",
    "timm",
    "albumentations",
    "cv2",
    "sqlalchemy",
    "psycopg",
    "pydantic_settings",
)


class VisualXaiError(Exception):
    """A bounded public error, never containing internal paths or evidence."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class AssetSource:
    asset_id: str
    filename: str
    path: Path


@dataclass(frozen=True)
class StoredPrediction:
    prediction_id: int
    model_name: str
    model_version: str
    scene_label: str
    scene_index: int
    scores: dict[str, float]


def _get_settings():
    from visual_asset_intelligence.core.config import get_settings

    return get_settings()


def visual_configuration() -> VisualLimeConfig:
    """Probe local setup without a database connection or heavy model import."""
    if os.getenv("VAI_XAI_VISUAL_ENABLED") != "1":
        return VisualLimeConfig()
    try:
        if not all(importlib.util.find_spec(name) for name in VISUAL_DEPENDENCIES):
            return VisualLimeConfig(enabled=True, status="unavailable")
        settings = _get_settings()
        configured = (
            settings.iaqa_enabled
            and settings.iaqa_device == "cpu"
            and 1 <= settings.iaqa_threads <= 8
            and settings.iaqa_checkpoint.is_file()
            and settings.scene_checkpoint.is_file()
        )
    except (ImportError, ValueError, OSError):
        configured = False
    return VisualLimeConfig(
        enabled=True,
        available=bool(configured),
        status="configured" if configured else "unavailable",
    )


def read_asset(asset_id: str) -> AssetSource:
    """Resolve a registered asset through the existing database, read-only."""
    from visual_asset_intelligence.database.models import Asset
    from visual_asset_intelligence.database.session import create_session

    with create_session() as session:
        asset = session.get(Asset, asset_id)
        if asset is None:
            raise VisualXaiError(404, "Registered asset not found.")
        return AssetSource(asset_id, asset.filename, Path(asset.file_path))


def read_prediction(asset_id, model_name, model_version) -> StoredPrediction:
    """Snapshot the latest exact-model prediction and close the DB session."""
    from visual_asset_intelligence.database.repositories.aesthetic_repository import (
        AestheticRepository,
    )
    from visual_asset_intelligence.database.session import create_session

    with create_session() as session:
        record = AestheticRepository(session).get_latest(
            asset_id, model_name, model_version
        )
        if record is None:
            raise VisualXaiError(404, "Matching stored IAQA prediction not found.")
        names = [row.attribute_name for row in record.attributes]
        if len(names) != len(ATTRIBUTES) or set(names) != set(ATTRIBUTES):
            raise VisualXaiError(409, "Stored prediction attributes are incomplete.")
        return StoredPrediction(
            prediction_id=record.id,
            model_name=record.model_name,
            model_version=record.model_version,
            scene_label=record.scene_label,
            scene_index=record.scene_class_index,
            scores={
                "overall_score": record.overall_score,
                **{row.attribute_name: row.score for row in record.attributes},
            },
        )


def load_verified_image(asset: AssetSource) -> Image.Image:
    """Hash the actual bytes decoded, with resolution and file-size limits."""
    path = asset.path.resolve()
    if not path.is_relative_to(ALLOWED_ROOT.resolve()):
        raise VisualXaiError(403, "Asset is outside the configured image directory.")
    try:
        if not path.is_file():
            raise VisualXaiError(404, "Registered asset image is missing.")
        with path.open("rb") as stream:
            data = stream.read(MAX_SOURCE_BYTES + 1)
        if len(data) > MAX_SOURCE_BYTES:
            raise VisualXaiError(413, "Registered image exceeds the file-size limit.")
        if hashlib.sha256(data).hexdigest() != asset.asset_id:
            raise VisualXaiError(409, "Registered image content has changed.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                width, height = image.size
                if width * height > MAX_SOURCE_PIXELS:
                    raise VisualXaiError(413, "Registered image exceeds 4M pixels.")
                if min(width, height) < 8 or image.format not in ALLOWED_FORMATS:
                    raise VisualXaiError(422, "Unsupported registered image.")
                image.verify()
            with Image.open(BytesIO(data)) as image:
                return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise VisualXaiError(413, "Registered image exceeds the pixel limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise VisualXaiError(422, "Registered image cannot be decoded.") from exc


@contextmanager
def acquire_predictor():
    """Reuse the IAQA service and its process-local inference lock."""
    from visual_asset_intelligence.services.iaqa_runtime import (
        IAQABusyError,
        exclusive_iaqa_predictor,
    )

    try:
        with exclusive_iaqa_predictor() as predictor:
            yield predictor
    except IAQABusyError as exc:
        raise VisualXaiError(429, "IAQA inference is busy. Try again later.") from exc


def _png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def explain_visual(payload: VisualLimeRequest) -> VisualLimeResult:
    """Use a fixed recorded scene and one shared multi-output LIME fit."""
    if not visual_configuration().available:
        raise VisualXaiError(503, "Visual LIME is disabled or not configured.")
    import numpy as np

    from visual_asset_intelligence.xai.visual_lime import (
        explain_image,
        render_boundaries,
        render_overlay,
        sample_masks,
        segment_image,
    )

    start = time.perf_counter()
    asset = read_asset(payload.asset_id)
    image = load_verified_image(asset)
    rgb = np.asarray(image)
    with acquire_predictor() as predictor:
        if payload.model_version and payload.model_version != predictor.model_version:
            raise VisualXaiError(409, "Requested model differs from loaded checkpoint.")
        stored = read_prediction(
            asset.asset_id, predictor.model_name, predictor.model_version
        )
        if (
            stored.model_name != predictor.model_name
            or stored.model_version != predictor.model_version
            or stored.scene_label not in SCENE_TO_INDEX
            or SCENE_TO_INDEX[stored.scene_label] != stored.scene_index
            or set(stored.scores) != set(TARGETS)
            or not all(math.isfinite(value) for value in stored.scores.values())
        ):
            raise VisualXaiError(409, "Stored prediction provenance is inconsistent.")
        try:
            segments = segment_image(
                rgb, requested=payload.regions, method=payload.segmentation
            )
            region_count = len(np.unique(segments))
            # Validate feasibility before making any model calls.
            sample_masks(region_count, payload.samples, payload.seed)
        except ValueError as exc:
            raise VisualXaiError(
                422, "Infeasible segmentation or sample count. Adjust regions/samples."
            ) from exc
        parity = {}
        calls = 0

        def predict(perturbed):
            nonlocal calls
            result = predictor.predict(perturbed, stored.scene_index)
            calls += 1
            if (
                result["model_name"] != stored.model_name
                or result["model_version"] != stored.model_version
                or result["scene_index"] != stored.scene_index
                or set(result["attributes"]) != set(ATTRIBUTES)
            ):
                raise VisualXaiError(
                    409, "Live model provenance differs from evidence."
                )
            scores = {
                "overall_score": float(result["overall_score"]),
                **{name: float(result["attributes"][name]) for name in ATTRIBUTES},
            }
            if not all(math.isfinite(value) for value in scores.values()):
                raise VisualXaiError(503, "IAQA returned a non-finite score.")
            if calls == 1:
                for name in TARGETS:
                    error = abs(scores[name] - stored.scores[name])
                    if error > PARITY_TOLERANCE:
                        raise VisualXaiError(
                            409,
                            "Live original prediction differs from stored evidence.",
                        )
                    parity[name] = {
                        "recorded": stored.scores[name],
                        "live": scores[name],
                        "absolute_error": error,
                    }
            return scores

        evidence = explain_image(
            rgb,
            segments,
            predict,
            samples=payload.samples,
            seed=payload.seed,
            baseline_mode=payload.baseline,
            kernel_width=0.25,
            alpha=0.1,
        )
        if calls != payload.samples or evidence.targets != TARGETS:
            raise VisualXaiError(503, "Unexpected visual explanation evidence.")

    # Display previews only; inference and segmentation used original resolution.
    preview = image.copy()
    preview.thumbnail((PREVIEW_EDGE, PREVIEW_EDGE), Image.Resampling.BILINEAR)
    preview_rgb = np.asarray(preview)
    preview_segments = np.asarray(
        Image.fromarray(segments).resize(preview.size, Image.Resampling.NEAREST)
    )
    targets = {}
    for index, name in enumerate(TARGETS):
        coefficients = evidence.coefficients[:, index]
        targets[name] = {
            "metrics": evidence.metrics[name],
            "parity": parity[name],
            "coefficients": coefficients.tolist(),
            "intercept": float(evidence.intercepts[index]),
            "overlay_png_base64": _png(
                render_overlay(preview_rgb, preview_segments, coefficients)
            ),
        }
    return VisualLimeResult(
        asset_id=asset.asset_id,
        filename=asset.filename,
        prediction_id=stored.prediction_id,
        model_name=stored.model_name,
        model_version=stored.model_version,
        scene_label=stored.scene_label,
        scene_index=stored.scene_index,
        request=payload,
        source_width=image.width,
        source_height=image.height,
        preview_width=preview.width,
        preview_height=preview.height,
        actual_regions=region_count,
        fit_count=evidence.fit_count,
        heldout_count=payload.samples - evidence.fit_count,
        model_calls=calls,
        elapsed_seconds=time.perf_counter() - start,
        original_png_base64=_png(preview),
        boundaries_png_base64=_png(render_boundaries(preview_rgb, preview_segments)),
        targets=targets,
    )
