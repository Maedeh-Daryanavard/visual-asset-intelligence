"""DINOv2-based visual embedding extraction."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from visual_asset_intelligence.preprocessing.image import load_rgb_image

DEFAULT_MODEL = "facebook/dinov2-small"


class DINOv2Embedder:
    """Extract normalized visual embeddings using DINOv2."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(device)

        self.processor = AutoImageProcessor.from_pretrained(model_name)

        self.model = AutoModel.from_pretrained(
            model_name,
            use_safetensors=True,
        )

        self.model.to(self.device)
        self.model.eval()

        self.embedding_dim = self.model.config.hidden_size

    @torch.inference_mode()
    def embed_images(
        self,
        images: list[Image.Image],
    ) -> np.ndarray:
        """Extract embeddings from a batch of RGB images."""

        if not images:
            raise ValueError("Image batch cannot be empty.")

        inputs = self.processor(
            images=images,
            return_tensors="pt",
        )

        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        outputs = self.model(**inputs)

        embeddings = outputs.last_hidden_state[:, 0, :]

        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1,
        )

        return embeddings.cpu().numpy().astype(np.float32)

    def embed_image(
        self,
        image_path: str | Path,
    ) -> np.ndarray:
        """Extract an embedding from a single image."""

        image = load_rgb_image(image_path)

        return self.embed_images([image])[0]
