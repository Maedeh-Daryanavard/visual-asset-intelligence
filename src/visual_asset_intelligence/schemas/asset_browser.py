"""Public metadata for the read-only asset browser."""

from datetime import datetime

from pydantic import BaseModel, Field


class AssetSummary(BaseModel):
    """Asset metadata without server-local file paths."""

    asset_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    filename: str
    file_size_bytes: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    image_format: str
    color_mode: str
    aspect_ratio: float = Field(gt=0)
    ingested_at: datetime


class AssetPage(BaseModel):
    """Stable, paginated asset list."""

    total: int = Field(ge=0)
    count: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
    assets: list[AssetSummary]
