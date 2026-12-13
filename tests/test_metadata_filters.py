"""Tests for structured metadata filter validation."""

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.schemas.metadata_filter import (
    MetadataFilter,
)


def test_empty_filter():
    filters = MetadataFilter()

    assert filters.is_active() is False


def test_active_filter():
    filters = MetadataFilter(min_width=400)

    assert filters.is_active() is True


def test_valid_combined_filters():
    filters = MetadataFilter(
        min_width=400,
        min_height=300,
        image_format="JPEG",
        orientation="landscape",
    )

    assert filters.min_width == 400
    assert filters.orientation == "landscape"


@pytest.mark.parametrize(
    "values",
    [
        {"min_width": 0},
        {"min_height": -1},
        {"max_width": 0},
        {"min_aspect_ratio": 0},
        {"max_file_size_bytes": -1},
        {"image_format": "INVALID"},
        {"orientation": "INVALID"},
        {"min_width": 800, "max_width": 400},
        {"min_height": 600, "max_height": 300},
        {
            "min_aspect_ratio": 2.0,
            "max_aspect_ratio": 1.0,
        },
    ],
)
def test_invalid_filters(values):
    with pytest.raises(ValidationError):
        MetadataFilter(**values)


def test_equal_minimum_and_maximum():
    filters = MetadataFilter(
        min_width=400,
        max_width=400,
    )

    assert filters.min_width == filters.max_width
