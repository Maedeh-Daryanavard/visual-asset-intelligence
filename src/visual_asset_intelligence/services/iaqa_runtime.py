"""Lazy, single-resident-model IAQA serving and shared inference slot."""

import gc
import pickle
import re
from contextlib import contextmanager
from threading import Lock
from typing import Literal

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES

ModelChoice = Literal["teacher", "student"]
MODEL_NAMES = {
    "teacher": "scene-aware-vit",
    "student": "scene-aware-hybrid-snn",
}


class IAQABusyError(RuntimeError):
    """The process already owns the shared inference slot."""


class IAQAUnavailableError(RuntimeError):
    """The selected model cannot be used with the current configuration."""


def get_settings():
    # Keep runtime policy and lock tests independent of database extras.
    from visual_asset_intelligence.core.config import get_settings as load_settings

    return load_settings()


def resolve_model(settings, model: ModelChoice | None = None) -> ModelChoice:
    selected = model if model is not None else settings.iaqa_default_model
    if selected not in MODEL_NAMES:
        raise ValueError("Unknown IAQA model.")
    return selected


def configuration(settings, model: ModelChoice) -> dict:
    """Describe configuration only; never deserialize weights or hash checkpoints."""
    student = model == "student"
    enabled = settings.iaqa_enabled and (not student or settings.iaqa_student_enabled)
    checkpoint = (
        settings.iaqa_student_checkpoint if student else settings.iaqa_checkpoint
    )
    device = "cpu" if student else settings.iaqa_device
    files_available = checkpoint.is_file() and settings.scene_checkpoint.is_file()
    valid = settings.iaqa_threads > 0 and (
        not student
        or bool(re.fullmatch(r"[a-f0-9]{64}", settings.iaqa_student_sha256 or ""))
    )
    if not enabled:
        status = "disabled"
    elif not valid:
        status = "invalid_configuration"
    elif not files_available:
        status = "missing_checkpoint"
    else:
        status = "configured"
    return {
        "model": model,
        "model_name": MODEL_NAMES[model],
        "backbone": "ResNet-18 + two IF layers" if student else "DINOv2 ViT-S/14",
        "device": device,
        "enabled": enabled,
        "checkpoints_available": files_available,
        "status": status,
        "configured": status == "configured",
    }


def _build_service(settings, model: ModelChoice):
    """Import only the selected predictor and the shared scene architecture."""
    import torch

    from visual_asset_intelligence.models.scene.classifier import SceneClassifier
    from visual_asset_intelligence.services.iaqa_service import IAQAService

    device = "cpu" if model == "student" else settings.iaqa_device
    torch.set_num_threads(settings.iaqa_threads)
    classifier = SceneClassifier(
        checkpoint_path=settings.scene_checkpoint,
        device=device,
    )
    if model == "teacher":
        from visual_asset_intelligence.models.iaqa.predictor import IAQAPredictor

        predictor = IAQAPredictor(
            checkpoint_path=settings.iaqa_checkpoint,
            device=device,
        )
    else:
        from visual_asset_intelligence.models.hybrid_student.predictor import (
            HybridStudentPredictor,
        )

        predictor = HybridStudentPredictor(
            checkpoint_path=settings.iaqa_student_checkpoint,
            expected_sha256=settings.iaqa_student_sha256,
        )
    return IAQAService(scene_classifier=classifier, predictor=predictor)


class ModelSlot:
    """At most one cached IAQA service; no model switching during a lease."""

    def __init__(self, builder):
        self._builder = builder
        self._lock = Lock()
        self._resident = None
        self._identity = None
        self._key = None

    def snapshot(self):
        # Publish only immutable metadata. Do not retain a service reference.
        return self._identity

    @contextmanager
    def acquire(self, settings, model: ModelChoice):
        info = configuration(settings, model)
        if not info["configured"]:
            raise IAQAUnavailableError(f"Selected model is {info['status']}.")
        key = (
            model,
            settings.scene_checkpoint.resolve(),
            (
                settings.iaqa_student_checkpoint.resolve()
                if model == "student"
                else settings.iaqa_checkpoint.resolve()
            ),
            info["device"],
            settings.iaqa_threads,
            settings.iaqa_student_sha256 if model == "student" else None,
        )
        if not self._lock.acquire(blocking=False):
            raise IAQABusyError("IAQA inference is busy.")
        try:
            if self._resident is None or self._key != key:
                # The teacher's forward hooks can form cycles. Drop the
                # reference and collect before constructing the next model.
                self._identity = None
                self._key = None
                self._resident = None
                gc.collect()
                try:
                    service = self._builder(settings, model)
                    predictor = service.predictor
                    if (
                        predictor.model_name != MODEL_NAMES[model]
                        or not isinstance(predictor.model_version, str)
                        or not re.fullmatch(
                            r"sha256-[a-f0-9]{64}", predictor.model_version
                        )
                        or (
                            model == "student"
                            and predictor.model_version
                            != f"sha256-{settings.iaqa_student_sha256}"
                        )
                    ):
                        raise IAQAUnavailableError("Model identity mismatch.")
                except (
                    ImportError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    EOFError,
                    pickle.UnpicklingError,
                    KeyError,
                    TypeError,
                ) as exc:
                    raise IAQAUnavailableError(
                        "Selected model could not be loaded."
                    ) from exc
                self._resident = service
                self._key = key
                self._identity = (model, predictor.model_version)
            yield self._resident
        finally:
            self._lock.release()


_slot = ModelSlot(_build_service)


@contextmanager
def acquire_iaqa_service(model: ModelChoice | None = None):
    settings = get_settings()
    selected = resolve_model(settings, model)
    with _slot.acquire(settings, selected) as service:
        yield service


def checked_prediction(service, image_path):
    result = service.predict_image(image_path)
    if (
        result.model_name != service.predictor.model_name
        or result.model_version != service.predictor.model_version
        or {attribute.name for attribute in result.attributes} != set(ATTRIBUTES)
    ):
        raise IAQAUnavailableError("Prediction identity or output contract mismatch.")
    return result


def predict_aesthetics(image_path, model: ModelChoice | None = None):
    with acquire_iaqa_service(model) as service:
        return checked_prediction(service, image_path)


def _serving_info(settings, selected, identity) -> dict:
    info = configuration(settings, selected)
    loaded = identity is not None and identity[0] == selected
    return {
        **info,
        "default_model": settings.iaqa_default_model,
        "scene_classifier": "ResNet-18",
        "num_scenes": 10,
        "num_attributes": len(ATTRIBUTES),
        "threads": settings.iaqa_threads,
        "model_loaded": loaded,
        "loaded_model": identity[0] if identity else None,
        "model_version": identity[1] if loaded else None,
        "max_resident_models": 1,
    }


def serving_info(model: ModelChoice | None = None) -> dict:
    settings = get_settings()
    return _serving_info(settings, resolve_model(settings, model), _slot.snapshot())


def serving_catalog() -> dict:
    settings = get_settings()
    identity = _slot.snapshot()
    return {
        "default_model": settings.iaqa_default_model,
        "max_resident_models": 1,
        "models": [
            _serving_info(settings, model, identity) for model in ("teacher", "student")
        ],
    }


@contextmanager
def exclusive_iaqa_predictor():
    """Visual LIME deliberately retains its validated Teacher-only behavior."""
    with acquire_iaqa_service("teacher") as service:
        yield service.predictor
