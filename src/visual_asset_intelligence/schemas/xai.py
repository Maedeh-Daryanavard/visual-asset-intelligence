"""Bounded HTTP contracts for numerical explanations of recorded responses."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.schemas.visual_xai import VisualLimeConfig
from visual_asset_intelligence.xai.counterfactual import Goal, Scenario

MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_CANDIDATES = 100
MAX_REFERENCES = 20
Rank = Annotated[int, Field(strict=True, ge=1, le=MAX_CANDIDATES)]
Operation = Literal["attribution", "shap", "what_if", "counterfactual"]


class RankingEvidenceRequest(BaseModel):
    """Use a complete, client-supplied recommendation response, not an asset ID."""

    model_config = ConfigDict(extra="forbid")
    recommendation: RecommendationResponse

    @field_validator("recommendation", mode="before")
    @classmethod
    def limit_candidate_evidence(cls, value):
        if isinstance(value, dict):
            rows = value.get("results")
            if isinstance(rows, list) and len(rows) > MAX_CANDIDATES:
                raise ValueError("Too many returned candidates.")
            if isinstance(rows, list):
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    match = row.get("preference_match")
                    if isinstance(match, dict):
                        for key in ("matches", "missing_attributes"):
                            entries = match.get(key)
                            if isinstance(entries, list) and len(entries) > 11:
                                raise ValueError("Too many preference attributes.")
        return value

    @field_validator("recommendation")
    @classmethod
    def limit_candidate_scope(cls, value):
        if not 1 <= value.count <= MAX_CANDIDATES:
            raise ValueError("Provide between 1 and 100 returned candidates.")
        if value.candidate_count > MAX_CANDIDATES:
            raise ValueError("Candidate count exceeds the supported scope.")
        return value


class AttributionRequest(RankingEvidenceRequest):
    compare_ranks: tuple[Rank, Rank] | None = None


class ShapRequest(RankingEvidenceRequest):
    target_rank: Rank
    reference_ranks: list[Rank] = Field(min_length=1, max_length=MAX_REFERENCES)


class WhatIfRequest(RankingEvidenceRequest):
    scenario: Scenario = Field(default_factory=Scenario)


class CounterfactualRequest(RankingEvidenceRequest):
    goal: Goal


class XaiResult(BaseModel):
    """Versioned envelope around the existing numerical explanation contract."""

    schema_version: Literal[1] = 1
    operation: Operation
    evidence_origin: Literal["client_supplied_recommendation"] = (
        "client_supplied_recommendation"
    )
    evidence_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    evidence_authenticated: Literal[False] = False
    result: dict[str, Any]


class XaiConfig(BaseModel):
    schema_version: Literal[1] = 1
    ranking_available: bool = True
    visual_lime_available: bool = False
    visual_lime: VisualLimeConfig = Field(default_factory=VisualLimeConfig)
    operations: list[Operation]
    max_body_bytes: int = MAX_BODY_BYTES
    max_candidates: int = MAX_CANDIDATES
    max_references: int = MAX_REFERENCES
    counterfactual_grid_step: float = 0.001
    scope: Literal["recorded_returned_candidates_only"] = (
        "recorded_returned_candidates_only"
    )
