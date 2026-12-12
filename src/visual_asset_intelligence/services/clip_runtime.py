"""Lazy-loading runtime service for CLIP."""

from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from visual_asset_intelligence.embeddings.clip import (
        CLIPEmbedder,
    )


_model: "CLIPEmbedder | None" = None

_model_lock = Lock()
_inference_lock = Lock()


def get_clip_embedder() -> "CLIPEmbedder":
    """Load CLIP once and reuse the model."""

    global _model

    with _model_lock:
        if _model is None:
            from visual_asset_intelligence.embeddings.clip import (
                CLIPEmbedder,
            )

            _model = CLIPEmbedder(
                device="cpu",
            )

        return _model


def embed_text_query(query: str) -> "np.ndarray":
    """Encode a text query using the shared model."""

    query = query.strip()

    if not query:
        raise ValueError("Text query must not be empty.")

    embedder = get_clip_embedder()

    with _inference_lock:
        return embedder.embed_text(query)


def is_clip_loaded() -> bool:
    """Return whether the CLIP model is initialized."""

    return _model is not None
