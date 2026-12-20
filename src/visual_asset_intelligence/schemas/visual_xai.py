"""Bounded HTTP contracts for fixed-scene visual LIME."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from visual_asset_intelligence.schemas.recommendation import AssetID, SceneLabel

MAX_SOURCE_BYTES = 25 * 1024 * 1024
MAX_SOURCE_PIXELS = 4_000_000
PREVIEW_EDGE = 384
MIN_SAMPLES = 64
MAX_SAMPLES = 256
PARITY_TOLERANCE = 1e-4


class VisualLimeRequest(BaseModel):
    """Explain a stored prediction, never a client-provided path or scene."""

    model_config = ConfigDict(extra="forbid", strict=True)
    asset_id: AssetID
    model_version: Annotated[str, Field(pattern=r"^sha256-[a-f0-9]{64}$")] | None = None
    segmentation: Literal["slic", "grid"] = "slic"
    regions: int = Field(default=24, ge=8, le=48)
    samples: int = Field(default=128, ge=MIN_SAMPLES, le=MAX_SAMPLES)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    baseline: Literal["region_mean", "gray"] = "region_mean"


class VisualLimeConfig(BaseModel):
    enabled: bool = False
    available: bool = False
    status: Literal["disabled", "unavailable", "configured"] = "disabled"
    min_samples: int = MIN_SAMPLES
    max_samples: int = MAX_SAMPLES
    min_regions: int = 8
    max_regions: int = 48
    max_source_pixels: int = MAX_SOURCE_PIXELS
    max_source_bytes: int = MAX_SOURCE_BYTES
    preview_edge: int = PREVIEW_EDGE
    parity_tolerance: float = PARITY_TOLERANCE
    device: Literal["cpu"] = "cpu"


class FidelityMetrics(BaseModel):
    weighted_mae: FiniteFloat = Field(ge=0)
    weighted_r2: FiniteFloat | None = None


class TargetMetrics(BaseModel):
    original_prediction: FiniteFloat
    all_off_prediction: FiniteFloat
    surrogate_original: FiniteFloat
    original_absolute_error: FiniteFloat = Field(ge=0)
    train: FidelityMetrics
    heldout: FidelityMetrics


class PredictionParity(BaseModel):
    recorded: FiniteFloat
    live: FiniteFloat
    absolute_error: FiniteFloat = Field(ge=0, le=PARITY_TOLERANCE)


class VisualTarget(BaseModel):
    metrics: TargetMetrics
    parity: PredictionParity
    coefficients: list[FiniteFloat]
    intercept: FiniteFloat
    overlay_png_base64: str


class VisualLimeResult(BaseModel):
    schema_version: Literal[1] = 1
    status: Literal["completed"] = "completed"
    method: Literal["visual_lime_weighted_ridge_v1"] = "visual_lime_weighted_ridge_v1"
    scope: Literal["fixed_scene_iaqa_regression"] = "fixed_scene_iaqa_regression"
    evidence_origin: Literal["stored_catalog_prediction"] = "stored_catalog_prediction"
    asset_id: AssetID
    filename: str
    prediction_id: int
    model_name: str
    model_version: str
    scene_label: SceneLabel
    scene_index: int
    request: VisualLimeRequest
    source_width: int
    source_height: int
    preview_width: int
    preview_height: int
    actual_regions: int
    fit_count: int
    heldout_count: int
    model_calls: int
    elapsed_seconds: FiniteFloat
    kernel_width: Literal[0.25] = 0.25
    ridge_alpha: Literal[0.1] = 0.1
    original_png_base64: str
    boundaries_png_base64: str
    targets: dict[str, VisualTarget]
