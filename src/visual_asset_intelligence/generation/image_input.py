"""Validate image bytes before handing them to any generation adapter."""

from dataclasses import dataclass, field
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from visual_asset_intelligence.generation.errors import InvalidImageInputError

MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
IMAGE_MEDIA_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
}


@dataclass(frozen=True)
class ImageInput:
    """A verified single-frame image; never accepts a path or remote URL."""

    data: bytes = field(repr=False)
    media_type: str = field(init=False)
    width: int = field(init=False)
    height: int = field(init=False)

    def __post_init__(self):
        if not isinstance(self.data, bytes) or not self.data:
            raise InvalidImageInputError("An image must contain non-empty bytes.")
        if len(self.data) > MAX_IMAGE_BYTES:
            raise InvalidImageInputError("Image exceeds the 25 MiB limit.")

        try:
            with Image.open(BytesIO(self.data)) as image:
                media_type = IMAGE_MEDIA_TYPES.get(image.format)
                if media_type is None:
                    raise InvalidImageInputError("Unsupported image format.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise InvalidImageInputError("Image exceeds the pixel limit.")
                if getattr(image, "n_frames", 1) != 1:
                    raise InvalidImageInputError("Animated images are not supported.")
                width, height = image.size
                image.load()
        except InvalidImageInputError:
            raise
        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError,
            SyntaxError,
            ValueError,
        ) as exc:
            raise InvalidImageInputError("Invalid or corrupted image.") from exc

        object.__setattr__(self, "media_type", media_type)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
