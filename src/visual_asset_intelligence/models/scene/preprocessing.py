"""Preprocessing for the pretrained scene classifier."""

from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_scene_transform(
    image_size: int = 160,
) -> transforms.Compose:
    """Reproduce the original validation preprocessing."""

    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


def preprocess_scene_image(
    image: Image.Image,
    image_size: int = 160,
):
    """Prepare an RGB image for scene classification."""

    transform = build_scene_transform(image_size)

    return transform(image.convert("RGB"))
