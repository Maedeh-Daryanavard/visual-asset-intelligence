"""Schemas for visual similarity search."""

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Search using an indexed visual asset."""

    asset_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    top_k: int = Field(default=5, ge=1, le=100)
    exclude_self: bool = True
    model_name: str | None = None
    score_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
    )


class SearchResult(BaseModel):
    """A retrieved visual asset."""

    asset_id: str
    filename: str
    model_name: str
    score: float


class SearchResponse(BaseModel):
    """Visual retrieval response."""

    query_asset_id: str | None = None
    count: int
    results: list[SearchResult]
