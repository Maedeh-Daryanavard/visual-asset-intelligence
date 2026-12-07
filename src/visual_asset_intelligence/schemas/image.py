"""Structured metadata schemas for visual assets."""

from datetime import datetime

from pydantic import BaseModel, Field


class ImageMetadata(BaseModel):
    """Metadata describing an ingested image."""

    asset_id: str = Field(min_length=64, max_length=64)
    filename: str
    file_path: str
    file_size_bytes: int = Field(gt=0)

    width: int = Field(gt=0)
    height: int = Field(gt=0)

    image_format: str
    color_mode: str
    aspect_ratio: float = Field(gt=0)

    ingested_at: datetime
