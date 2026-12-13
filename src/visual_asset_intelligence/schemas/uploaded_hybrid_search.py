"""Request schema for uploaded-image hybrid retrieval."""

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from visual_asset_intelligence.schemas.metadata_filter import (
    MetadataFilter,
)


class UploadedHybridSearchRequest(BaseModel):
    """Search options for an external query image."""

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

    filters: MetadataFilter | None = None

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
            raise ValueError("Text query cannot be blank.")

        return value

    @model_validator(mode="after")
    def validate_search_options(self):

        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k.")

        active_semantic_weight = self.semantic_weight if self.query is not None else 0.0

        if self.visual_weight + active_semantic_weight <= 0:
            raise ValueError("At least one active search weight must be positive.")

        return self
