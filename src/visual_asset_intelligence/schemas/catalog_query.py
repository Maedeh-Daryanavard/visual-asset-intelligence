"""Strict, model-independent contracts for a bounded catalog query language."""

from math import isclose
from typing import Annotated, Literal

from pydantic import Field, JsonValue, field_validator, model_validator

from visual_asset_intelligence.schemas.agent_tools import (
    AssetIdentifier,
    SceneLabel,
    TopK,
)
from visual_asset_intelligence.schemas.structured_generation import (
    StrictStructuredModel,
)

QueryOperation = Literal[
    "asset_count",
    "scene_count",
    "scene_distribution",
    "aesthetic_summary",
    "top_aesthetic",
    "visual_metadata_coverage",
]
Count = Annotated[int, Field(ge=0)]
StoredScene = Literal[SceneLabel, "unrecognized"]
AESTHETIC_OPERATIONS = frozenset(
    {"scene_count", "scene_distribution", "aesthetic_summary", "top_aesthetic"}
)


class CatalogQuery(StrictStructuredModel):
    """Only these operations and relevant typed filters may reach the compiler."""

    operation: QueryOperation
    scene: SceneLabel | None = None
    limit: TopK | None = None

    @model_validator(mode="after")
    def check_fields(self):
        if self.operation == "scene_count" and self.scene is None:
            raise ValueError("A scene is required for scene_count.")
        if self.scene is not None and self.operation not in {
            "scene_count",
            "aesthetic_summary",
            "top_aesthetic",
        }:
            raise ValueError("This operation does not accept a scene filter.")
        if self.limit is not None and self.operation != "top_aesthetic":
            raise ValueError("Only top_aesthetic accepts a result limit.")
        return self

    @property
    def effective_limit(self) -> int:
        return self.limit if self.limit is not None else 5


class CatalogIntentDecision(StrictStructuredModel):
    """The LLM may propose an operation, never query arguments or SQL."""

    operation: Literal[QueryOperation, "clarify"]


class CountRow(StrictStructuredModel):
    asset_count: Count


class SceneCountRow(StrictStructuredModel):
    scene: StoredScene
    asset_count: Count


class SummaryRow(StrictStructuredModel):
    asset_count: Count
    mean_score: float | None
    min_score: float | None
    max_score: float | None

    @model_validator(mode="after")
    def check_summary(self):
        metrics = (self.min_score, self.mean_score, self.max_score)
        if self.asset_count == 0:
            if any(value is not None for value in metrics):
                raise ValueError("An empty population must have null statistics.")
        elif any(value is None for value in metrics):
            raise ValueError("A nonempty population requires finite statistics.")
        elif (
            self.min_score > self.max_score
            or (
                self.mean_score < self.min_score
                and not isclose(self.mean_score, self.min_score)
            )
            or (
                self.mean_score > self.max_score
                and not isclose(self.mean_score, self.max_score)
            )
        ):
            raise ValueError("Invalid aesthetic summary.")
        return self


class TopAssetRow(StrictStructuredModel):
    asset_id: AssetIdentifier
    filename: str = Field(min_length=1, max_length=512)
    scene: StoredScene
    aesthetic_score: float

    @field_validator("filename")
    @classmethod
    def validate_basename(cls, value: str) -> str:
        if any(char in value for char in ("/", "\\", "\x00")):
            raise ValueError("Expected a public filename, not a path.")
        return value


class CoverageRow(StrictStructuredModel):
    catalog_assets: Count
    with_nonrejected_metadata: Count
    with_approved_metadata: Count
    with_unreviewed_metadata: Count

    @model_validator(mode="after")
    def check_counts(self):
        union = self.with_nonrejected_metadata
        approved = self.with_approved_metadata
        unreviewed = self.with_unreviewed_metadata
        if not (
            max(approved, unreviewed)
            <= union
            <= min(self.catalog_assets, approved + unreviewed)
        ):
            raise ValueError("Inconsistent metadata coverage.")
        return self


class CatalogQueryResult(StrictStructuredModel):
    query: CatalogQuery
    source: Literal["postgresql"] = "postgresql"
    recipe_version: Literal["catalog-query-v1"] = "catalog-query-v1"
    model_name: str | None = None
    model_version: str | None = None
    rows: list[dict[str, JsonValue]] = Field(max_length=11)

    @model_validator(mode="after")
    def check_rows(self):
        # Revalidate result shape at the API boundary, even for injected handlers.
        op = self.query.operation
        row_models = {
            "asset_count": CountRow,
            "scene_count": SceneCountRow,
            "scene_distribution": SceneCountRow,
            "aesthetic_summary": SummaryRow,
            "top_aesthetic": TopAssetRow,
            "visual_metadata_coverage": CoverageRow,
        }
        for row in self.rows:
            row_models[op].model_validate(row, strict=True)
        if op == "top_aesthetic":
            identities = [row["asset_id"] for row in self.rows]
            if (
                len(self.rows) > self.query.effective_limit
                or len(set(identities)) != len(identities)
                or (
                    self.query.scene is not None
                    and any(row["scene"] != self.query.scene for row in self.rows)
                )
            ):
                raise ValueError("Invalid ranked catalog evidence.")
            expected = sorted(
                self.rows, key=lambda row: (-row["aesthetic_score"], row["asset_id"])
            )
            if self.rows != expected:
                raise ValueError("Invalid ranked catalog order.")
        elif op == "scene_distribution":
            scenes = [row["scene"] for row in self.rows]
            if len(set(scenes)) != len(scenes):
                raise ValueError("Duplicate scene groups.")
            if any(row["asset_count"] == 0 for row in self.rows):
                raise ValueError("Unexpected empty scene group.")
        elif len(self.rows) != 1:
            raise ValueError("Expected one aggregate result.")
        elif op == "scene_count" and self.rows[0]["scene"] != self.query.scene:
            raise ValueError("Unexpected scene identity.")
        return self
