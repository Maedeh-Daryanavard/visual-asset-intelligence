"""Tests for image validation and ingestion."""

import shutil

import pytest
from PIL import Image

from visual_asset_intelligence.ingestion.hashing import calculate_sha256
from visual_asset_intelligence.ingestion.pipeline import (
    ingest_directory,
    ingest_image,
)
from visual_asset_intelligence.ingestion.validator import (
    ImageValidationError,
    validate_image,
)


@pytest.fixture
def sample_image(tmp_path):
    """Create a temporary valid image."""

    image_path = tmp_path / "sample.jpg"

    image = Image.new(
        "RGB",
        (100, 80),
        color="blue",
    )

    image.save(image_path)

    return image_path


def test_validate_valid_image(sample_image):
    result = validate_image(sample_image)

    assert result == sample_image.resolve()


def test_missing_image(tmp_path):
    missing_path = tmp_path / "missing.jpg"

    with pytest.raises(ImageValidationError):
        validate_image(missing_path)


def test_unsupported_extension(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Not an image")

    with pytest.raises(ImageValidationError):
        validate_image(file_path)


def test_corrupted_image(tmp_path):
    file_path = tmp_path / "corrupted.jpg"
    file_path.write_bytes(b"Invalid image content")

    with pytest.raises(ImageValidationError):
        validate_image(file_path)


def test_sha256_length(sample_image):
    image_hash = calculate_sha256(sample_image)

    assert len(image_hash) == 64


def test_duplicate_hash(sample_image, tmp_path):
    duplicate = tmp_path / "duplicate.jpg"

    shutil.copyfile(sample_image, duplicate)

    assert calculate_sha256(sample_image) == calculate_sha256(duplicate)


def test_different_image_hash(sample_image, tmp_path):
    different_image = tmp_path / "different.jpg"

    Image.new("RGB", (100, 80), "red").save(different_image)

    assert calculate_sha256(sample_image) != calculate_sha256(different_image)


def test_image_metadata(sample_image):
    metadata = ingest_image(sample_image)

    assert metadata.filename == "sample.jpg"
    assert metadata.width == 100
    assert metadata.height == 80
    assert metadata.image_format == "JPEG"
    assert metadata.color_mode == "RGB"
    assert metadata.aspect_ratio == 1.25


def test_directory_duplicate_detection(sample_image, tmp_path):
    duplicate = tmp_path / "duplicate.jpg"

    shutil.copyfile(sample_image, duplicate)

    assets = ingest_directory(tmp_path)

    assert len(assets) == 1


def test_directory_skips_corrupted_images(sample_image, tmp_path):
    corrupted = tmp_path / "corrupted.jpg"
    corrupted.write_bytes(b"Invalid image")

    assets = ingest_directory(tmp_path)

    assert len(assets) == 1


def test_empty_directory(tmp_path):
    assets = ingest_directory(tmp_path)

    assert assets == []
