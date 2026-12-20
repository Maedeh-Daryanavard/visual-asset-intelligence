from contextlib import contextmanager
from threading import Lock

from visual_asset_intelligence.core.config import get_settings

_service = None
_model_lock = Lock()
_inference_lock = Lock()


def get_iaqa_service():
    global _service

    settings = get_settings()

    if not settings.iaqa_enabled:
        raise RuntimeError("IAQA service is disabled.")

    with _model_lock:
        if _service is None:
            import torch

            from visual_asset_intelligence.models.iaqa.predictor import (
                IAQAPredictor,
            )
            from visual_asset_intelligence.models.scene.classifier import (
                SceneClassifier,
            )
            from visual_asset_intelligence.services.iaqa_service import (
                IAQAService,
            )

            if settings.iaqa_threads < 1:
                raise RuntimeError("Invalid IAQA thread count.")

            if not settings.iaqa_checkpoint.is_file():
                raise FileNotFoundError("IAQA checkpoint is missing.")

            if not settings.scene_checkpoint.is_file():
                raise FileNotFoundError("Scene checkpoint is missing.")

            torch.set_num_threads(settings.iaqa_threads)

            _service = IAQAService(
                scene_classifier=SceneClassifier(
                    checkpoint_path=settings.scene_checkpoint,
                    device=settings.iaqa_device,
                ),
                predictor=IAQAPredictor(
                    checkpoint_path=settings.iaqa_checkpoint,
                    device=settings.iaqa_device,
                ),
            )

    return _service


def predict_aesthetics(image_path):
    service = get_iaqa_service()

    with _inference_lock:
        return service.predict_image(image_path)


def is_model_loaded():
    return _service is not None


class IAQABusyError(RuntimeError):
    """The process already owns the shared inference slot."""


@contextmanager
def exclusive_iaqa_predictor():
    """Share the existing IAQA model and serialize a bounded explanation run."""
    if not _inference_lock.acquire(blocking=False):
        raise IAQABusyError("IAQA inference is busy.")
    try:
        yield get_iaqa_service().predictor
    finally:
        _inference_lock.release()
