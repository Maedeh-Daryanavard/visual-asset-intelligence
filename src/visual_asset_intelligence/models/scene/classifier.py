"""Pretrained ResNet-18 scene classification inference."""

from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18

from visual_asset_intelligence.models.scene.labels import (
    NUM_SCENE_CLASSES,
    SCENE_LABELS,
)
from visual_asset_intelligence.models.scene.preprocessing import (
    build_scene_transform,
)
from visual_asset_intelligence.preprocessing.image import (
    load_rgb_image,
)

DEFAULT_CHECKPOINT = Path("weights/scene/best.pt")


class SceneClassifier:
    """Classify images into ten scene categories."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        args = checkpoint["args"]

        if args["model"] != "resnet18":
            raise ValueError("Expected a ResNet-18 checkpoint.")

        self.image_size = int(args["img_size"])

        self.model = resnet18(weights=None)

        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            NUM_SCENE_CLASSES,
        )

        self.model.load_state_dict(
            checkpoint["model"],
            strict=True,
        )

        self.model.to(self.device)
        self.model.eval()

        self.transform = build_scene_transform(self.image_size)

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
    ) -> dict:
        """Predict the scene category of an RGB image."""

        tensor = self.transform(image.convert("RGB"))

        tensor = tensor.unsqueeze(0).to(self.device)

        logits = self.model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0]

        confidence, class_index = probabilities.max(dim=0)

        index = int(class_index.item())

        return {
            "label": SCENE_LABELS[index],
            "class_index": index,
            "confidence": float(confidence.item()),
            "probabilities": {
                label: float(probabilities[i].item())
                for i, label in enumerate(SCENE_LABELS)
            },
        }

    def predict_image(
        self,
        image_path: str | Path,
    ) -> dict:
        """Classify an image from its file path."""

        image = load_rgb_image(image_path)

        return self.predict(image)
