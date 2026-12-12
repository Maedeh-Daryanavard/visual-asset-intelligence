"""Schemas for semantic text-to-image retrieval."""

from pydantic import BaseModel, Field, field_validator

from visual_asset_intelligence.schemas.retrieval import (
    SearchResult,
)


class TextSearchRequest(BaseModel):
    """Request for text-to-image retrieval."""

    query: str = Field(
        min_length=1,
        max_length=1000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
    )

    score_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Search query must not be empty.")

        return value


class TextSearchResponse(BaseModel):
    """Response from semantic retrieval."""

    query: str

    model_name: str

    count: int = Field(ge=0)

    results: list[SearchResult]

    encoding_latency_ms: float = Field(ge=0)

    retrieval_latency_ms: float = Field(ge=0)

    total_latency_ms: float = Field(ge=0)
