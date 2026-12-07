"""Image loading and preprocessing utilities."""

from pathlib import Path

from PIL import Image, ImageOps

from visual_asset_intelligence.ingestion.validator import validate_image


def load_rgb_image(image_path: str | Path) -> Image.Image:
    """Load a validated image in RGB format."""

    path = validate_image(image_path)

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)

        return image.convert("RGB")
