"""Image ingestion pipeline."""

import logging
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from visual_asset_intelligence.ingestion.hashing import calculate_sha256
from visual_asset_intelligence.ingestion.validator import (
    SUPPORTED_EXTENSIONS,
    ImageValidationError,
    validate_image,
)
from visual_asset_intelligence.schemas.image import ImageMetadata

logger = logging.getLogger(__name__)


def ingest_image(image_path: str | Path) -> ImageMetadata:
    """Validate an image and extract structured metadata."""

    path = validate_image(image_path)

    asset_id = calculate_sha256(path)

    with Image.open(path) as image:
        width, height = image.size

        metadata = ImageMetadata(
            asset_id=asset_id,
            filename=path.name,
            file_path=str(path),
            file_size_bytes=path.stat().st_size,
            width=width,
            height=height,
            image_format=image.format or "UNKNOWN",
            color_mode=image.mode,
            aspect_ratio=round(width / height, 4),
            ingested_at=datetime.now(timezone.utc),
        )

    logger.info("Image ingested: %s", path.name)

    return metadata


def ingest_directory(
    directory: str | Path,
) -> list[ImageMetadata]:
    """Ingest unique images from a directory recursively."""

    directory_path = Path(directory)

    if not directory_path.is_dir():
        raise NotADirectoryError(f"Directory not found: {directory_path}")

    assets: list[ImageMetadata] = []
    seen_hashes: set[str] = set()

    for path in sorted(directory_path.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            metadata = ingest_image(path)

            if metadata.asset_id in seen_hashes:
                logger.warning("Duplicate image skipped: %s", path.name)
                continue

            seen_hashes.add(metadata.asset_id)
            assets.append(metadata)

        except (ImageValidationError, OSError) as exc:
            logger.warning("Image skipped: %s - %s", path.name, exc)

    return assets
