"""Lazy initialization of the visual embedding model."""

from threading import Lock

_model = None
_model_lock = Lock()
_inference_lock = Lock()


def get_embedder():
    """Load the embedding model only when required."""

    global _model

    with _model_lock:
        if _model is None:
            from visual_asset_intelligence.embeddings.dinov2 import (
                DINOv2Embedder,
            )

            _model = DINOv2Embedder()

    return _model


def embed_query_image(image):
    """Extract a query embedding safely."""

    model = get_embedder()

    with _inference_lock:
        return model.embed_images([image])[0]
