"""Request and response schemas for hybrid image retrieval."""

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from visual_asset_intelligence.schemas.metadata_filter import MetadataFilter


class HybridSearchRequest(BaseModel):
    """Input parameters for hybrid retrieval."""

    filters: MetadataFilter | None = None

    eligible_assets: int | None = Field(
        default=None,
        ge=0,
    )
    asset_id: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    filter_latency_ms: float = Field(
        default=0.0,
        ge=0.0,
    )
    query: str | None = Field(
        default=None,
        max_length=1000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
    )

    candidate_k: int = Field(
        default=20,
        ge=1,
        le=100,
    )

    visual_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
    )

    semantic_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
    )

    rrf_k: int = Field(
        default=60,
        ge=1,
        le=1000,
    )

    exclude_self: bool = True

    @field_validator("query")
    @classmethod
    def validate_query(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = value.strip()

        if not value:
            raise ValueError("Query must not be blank.")

        return value

    @model_validator(mode="after")
    def validate_search(self):
        if self.asset_id is None and self.query is None:
            raise ValueError("Provide an asset ID, a text query, or both.")

        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be at least top_k.")

        active_weight = 0.0

        if self.asset_id is not None:
            active_weight += self.visual_weight

        if self.query is not None:
            active_weight += self.semantic_weight

        if active_weight <= 0:
            raise ValueError("At least one active search weight must be positive.")

        return self


class HybridSearchResult(BaseModel):
    """A fused retrieval result with ranking evidence."""

    asset_id: str
    filename: str

    visual_rank: int | None = Field(
        default=None,
        ge=1,
    )

    semantic_rank: int | None = Field(
        default=None,
        ge=1,
    )

    visual_score: FiniteFloat | None = None
    semantic_score: FiniteFloat | None = None

    visual_contribution: FiniteFloat = Field(
        default=0.0,
        ge=0.0,
    )

    semantic_contribution: FiniteFloat = Field(
        default=0.0,
        ge=0.0,
    )

    fusion_score: FiniteFloat = Field(ge=0.0)


class HybridSearchResponse(BaseModel):
    """Output of the hybrid retrieval engine."""

    query_asset_id: str | None = None
    query: str | None = None

    visual_weight: float = Field(ge=0.0, le=1.0)
    semantic_weight: float = Field(ge=0.0, le=1.0)

    rrf_k: int = Field(ge=1)

    visual_candidates: int = Field(ge=0)
    semantic_candidates: int = Field(ge=0)
    unique_candidates: int = Field(ge=0)

    count: int = Field(ge=0)

    results: list[HybridSearchResult]

    visual_latency_ms: float = Field(ge=0.0)
    semantic_latency_ms: float = Field(ge=0.0)
    fusion_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)
    filters: MetadataFilter | None = None

    eligible_assets: int | None = Field(
        default=None,
        ge=0,
    )

    filter_latency_ms: float = Field(
        default=0.0,
        ge=0.0,
    )
    query_source: Literal[
        "indexed",
        "uploaded",
        "text",
    ] = "text"

    query_filename: str | None = None

    image_encoding_latency_ms: float = Field(
        default=0.0,
        ge=0.0,
    )
