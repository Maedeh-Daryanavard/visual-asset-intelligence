"""CLIP multimodal embedding extraction."""

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPConfig, CLIPModel, CLIPProcessor

from visual_asset_intelligence.preprocessing.image import load_rgb_image

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_CONFIG_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CLIP_WEIGHTS_REVISION = "c237dc49a33fc61debc9276459120b7eac67e7ef"


class CLIPEmbedder:
    """Extract normalized image and text embeddings using CLIP."""

    def __init__(
        self,
        model_name: str = DEFAULT_CLIP_MODEL,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(device)

        offline = os.getenv("HF_HUB_OFFLINE") == "1"

        if offline and model_name == DEFAULT_CLIP_MODEL:
            config_snapshot = snapshot_download(
                repo_id=model_name,
                revision=CLIP_CONFIG_REVISION,
                local_files_only=True,
            )

            weights_snapshot = snapshot_download(
                repo_id=model_name,
                revision=CLIP_WEIGHTS_REVISION,
                local_files_only=True,
            )

            self.processor = CLIPProcessor.from_pretrained(
                config_snapshot,
                use_fast=False,
                local_files_only=True,
            )

            config = CLIPConfig.from_pretrained(
                config_snapshot,
                local_files_only=True,
            )

            self.model = CLIPModel.from_pretrained(
                weights_snapshot,
                config=config,
                use_safetensors=True,
                local_files_only=True,
            )

        else:
            self.processor = CLIPProcessor.from_pretrained(
                model_name,
                use_fast=False,
            )

            self.model = CLIPModel.from_pretrained(
                model_name,
                use_safetensors=True,
            )

        self.model.to(self.device)
        self.model.eval()

        self.embedding_dim = self.model.config.projection_dim

    def _normalize_features(
        self,
        features: torch.Tensor,
    ) -> np.ndarray:
        """Convert projected features to normalized NumPy vectors."""

        if not isinstance(features, torch.Tensor):
            features = features.pooler_output

        features = features.float()

        features = F.normalize(
            features,
            p=2,
            dim=-1,
        )

        return features.detach().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def embed_images(
        self,
        images: list[Image.Image],
    ) -> np.ndarray:
        """Generate normalized embeddings for a batch of images."""

        if not images:
            raise ValueError("Image batch must not be empty.")

        rgb_images = [image.convert("RGB") for image in images]

        try:
            inputs = self.processor(
                images=rgb_images,
                return_tensors="pt",
            )

            inputs = {key: value.to(self.device) for key, value in inputs.items()}

            features = self.model.get_image_features(**inputs)

            return self._normalize_features(features)

        finally:
            for image in rgb_images:
                image.close()

    def embed_image(
        self,
        image_path: str | Path,
    ) -> np.ndarray:
        """Generate an embedding for a single image file."""

        image = load_rgb_image(image_path)

        try:
            return self.embed_images([image])[0]
        finally:
            image.close()

    @torch.inference_mode()
    def embed_texts(
        self,
        texts: list[str],
    ) -> np.ndarray:
        """Generate normalized embeddings for text queries."""

        if not texts:
            raise ValueError("Text batch must not be empty.")

        if any(not text.strip() for text in texts):
            raise ValueError("Text queries must not be empty.")

        max_length = self.model.config.text_config.max_position_embeddings

        inputs = self.processor(
            text=texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        features = self.model.get_text_features(**inputs)

        return self._normalize_features(features)

    def embed_text(self, text: str) -> np.ndarray:
        """Generate an embedding for a single text query."""

        return self.embed_texts([text])[0]
