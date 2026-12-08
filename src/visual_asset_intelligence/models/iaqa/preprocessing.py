"""Validation preprocessing for the original IAQA model."""

import inspect

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_iaqa_transform(
    image_size: int = 336,
) -> A.Compose:
    """Reproduce the original validation transform."""

    parameters = inspect.signature(A.PadIfNeeded).parameters

    pad_kwargs = {"fill": 0} if "fill" in parameters else {"value": 0}

    return A.Compose(
        [
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=cv2.BORDER_CONSTANT,
                **pad_kwargs,
            ),
            A.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
            ToTensorV2(),
        ]
    )


def preprocess_iaqa_image(
    image: Image.Image,
    image_size: int = 336,
) -> torch.Tensor:
    """Convert an RGB image into a normalized tensor."""

    transform = build_iaqa_transform(image_size)

    array = np.asarray(image.convert("RGB"))

    return transform(image=array)["image"]
