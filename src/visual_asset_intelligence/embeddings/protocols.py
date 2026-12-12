"""Interfaces for interchangeable image embedding models."""

from typing import Protocol

import numpy as np
from PIL import Image


class ImageEmbedder(Protocol):
    """Common interface for image embedding models."""

    model_name: str
    embedding_dim: int

    def embed_images(
        self,
        images: list[Image.Image],
    ) -> np.ndarray:
        """Extract embeddings for a batch of images."""
        ...
