"""Validate image files before further processing."""

import warnings
from pathlib import Path

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}

MAX_FILE_SIZE = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000


class ImageValidationError(ValueError):
    """Raised when an image fails validation."""


def validate_image(image_path: str | Path) -> Path:
    """Validate an image and return its resolved path."""

    path = Path(image_path).resolve()

    if not path.is_file():
        raise ImageValidationError(f"Image file not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(f"Unsupported file extension: {path.suffix}")

    if path.stat().st_size > MAX_FILE_SIZE:
        raise ImageValidationError("Image exceeds maximum file size.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with Image.open(path) as image:
                if image.format not in SUPPORTED_FORMATS:
                    raise ImageValidationError(
                        f"Unsupported image format: {image.format}"
                    )

                width, height = image.size

                if width * height > MAX_IMAGE_PIXELS:
                    raise ImageValidationError("Image exceeds maximum pixel count.")

                image.verify()

            with Image.open(path) as image:
                image.load()

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ImageValidationError(f"Invalid or corrupted image: {path.name}") from exc

    return path
