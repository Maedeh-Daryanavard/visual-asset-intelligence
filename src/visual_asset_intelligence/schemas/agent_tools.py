"""Bounded model-facing tool proposals; no arbitrary commands or paths."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue, StringConstraints

from visual_asset_intelligence.schemas.structured_generation import (
    StrictStructuredModel,
)

ToolName = Literal[
    "image_search",
    "visual_similarity",
    "asset_details",
    "aesthetic_results",
    "visual_metadata",
    "recommend_images",
    "catalog_query",
]
AssetIdentifier = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
SearchText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)
]
TopK = Annotated[int, Field(ge=1, le=10)]
SceneLabel = Literal[
    "animal",
    "architecture",
    "cityscape",
    "human",
    "indoor",
    "landscape",
    "night",
    "other",
    "plant",
    "static",
]


class ToolCall(StrictStructuredModel):
    """A proposal only; validation and dispatch belong to the registry."""

    name: ToolName
    arguments: dict[str, JsonValue] = Field(max_length=5)


class ImageSearchArgs(StrictStructuredModel):
    query: SearchText
    top_k: TopK = 5


class AssetArgs(StrictStructuredModel):
    asset_id: AssetIdentifier


class VisualSimilarityArgs(AssetArgs):
    top_k: TopK = 5


class VisualMetadataArgs(AssetArgs):
    limit: TopK = 5


class RecommendImagesArgs(ImageSearchArgs):
    target_scene: SceneLabel | None = None


class ToolResult(StrictStructuredModel):
    """Bounded handler evidence, never assumed to be a verified fact."""

    name: ToolName
    data: dict[str, JsonValue]
