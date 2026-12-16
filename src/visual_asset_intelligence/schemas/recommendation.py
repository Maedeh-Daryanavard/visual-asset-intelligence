"""Schemas for context-aware visual asset recommendations."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    FiniteFloat,
    StringConstraints,
    model_validator,
)

from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
)
from visual_asset_intelligence.schemas.preferences import (
    AttributeName,
    PreferenceProfile,
)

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

MissingPredictionPolicy = Literal[
    "retrieval_only",
    "redistribute",
    "exclude",
]
ContextMatchingMode = Literal[
    "exact",
    "confidence_weighted",
]
PreferenceMissingPolicy = Literal[
    "strict",
    "available_only",
]
UnitScore = Annotated[
    FiniteFloat,
    Field(ge=0.0, le=1.0),
]

NonNegativeScore = Annotated[
    FiniteFloat,
    Field(ge=0.0),
]

NonEmptyString = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=255,
    ),
]

AssetID = Annotated[
    str,
    StringConstraints(
        pattern=r"^[a-f0-9]{64}$",
    ),
]


class RecommendationWeights(BaseModel):
    """Relative weights of recommendation criteria."""

    retrieval: UnitScore = 0.60
    aesthetic: UnitScore = 0.25
    context: UnitScore = 0.15
    preference: UnitScore = 0.0

    @model_validator(mode="after")
    def validate_weights(self):
        """Require at least one positive weight."""

        total = self.retrieval + self.aesthetic + self.context + self.preference

        if total <= 0:
            raise ValueError("At least one recommendation weight must be positive.")

        return self


class RecommendationRequest(BaseModel):
    """Request for context-aware personalized recommendation."""

    retrieval: HybridSearchRequest

    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
    )

    target_scene: SceneLabel | None = None

    context_matching_mode: ContextMatchingMode = "exact"

    weights: RecommendationWeights = Field(
        default_factory=RecommendationWeights,
    )

    aesthetic_model_name: NonEmptyString = "scene-aware-vit"

    aesthetic_model_version: NonEmptyString

    missing_prediction_policy: MissingPredictionPolicy = "retrieval_only"

    preference_profile: PreferenceProfile | None = None

    preference_profile_id: UUID | None = None

    preference_missing_policy: PreferenceMissingPolicy = "strict"

    @model_validator(mode="after")
    def validate_request(self):
        """Validate candidate pool and active criteria."""

        if self.top_k > self.retrieval.top_k:
            raise ValueError(
                "Recommendation top_k cannot exceed the retrieval candidate pool."
            )

        if (
            self.preference_profile is not None
            and self.preference_profile_id is not None
        ):
            raise ValueError("Provide either an inline profile or a stored profile ID.")

        has_preferences = (
            self.preference_profile is not None
            or self.preference_profile_id is not None
        )

        if has_preferences and "weights" not in self.model_fields_set:
            self.weights = RecommendationWeights(
                retrieval=0.45,
                aesthetic=0.20,
                context=0.15,
                preference=0.20,
            )

        if self.weights.preference > 0 and not has_preferences:
            raise ValueError(
                "A preference profile is required for positive preference weight."
            )

        active_weight = self.weights.retrieval + self.weights.aesthetic

        if self.target_scene is not None:
            active_weight += self.weights.context

        if has_preferences:
            active_weight += self.weights.preference

        if active_weight <= 0:
            raise ValueError(
                "At least one active recommendation "
                "criterion must have a positive weight."
            )

        return self


class RecommendationComponents(BaseModel):
    """Normalized criterion scores before weighting."""

    retrieval: UnitScore

    aesthetic: UnitScore | None = None

    context: UnitScore | None = None

    preference: UnitScore | None = None


class RecommendationContributions(BaseModel):
    """Weighted contributions to the final score."""

    retrieval: UnitScore = 0.0

    aesthetic: UnitScore = 0.0

    context: UnitScore = 0.0

    preference: UnitScore = 0.0


class AttributeMatchExplanation(BaseModel):
    """Explain one attribute preference match."""

    attribute_name: AttributeName

    raw_score: FiniteFloat | None = None

    normalized_score: UnitScore | None = None

    target: UnitScore

    importance: UnitScore

    similarity: UnitScore | None = None

    contribution: UnitScore = 0.0

    ranking_contribution: UnitScore = 0.0

    available: bool


class PreferenceMatchExplanation(BaseModel):
    """Structured explanation of personalized matching."""

    score: UnitScore | None = None

    coverage: UnitScore

    active_attributes: int = Field(ge=0, le=11)

    matched_attributes: int = Field(ge=0, le=11)

    missing_attributes: list[AttributeName] = Field(
        default_factory=list,
    )

    matches: list[AttributeMatchExplanation] = Field(
        default_factory=list,
    )

    policy: PreferenceMissingPolicy


class RecommendationResult(BaseModel):
    """A single ranked visual asset recommendation."""

    asset_id: AssetID

    filename: str = Field(min_length=1)

    rank: int = Field(ge=1)

    retrieval_rank: int = Field(ge=1)

    retrieval_fusion_score: NonNegativeScore

    aesthetic_prediction_available: bool

    overall_aesthetic_score: FiniteFloat | None = None

    scene_label: SceneLabel | None = None

    scene_confidence: UnitScore | None = None

    aesthetic_model_name: NonEmptyString | None = None

    aesthetic_model_version: NonEmptyString | None = None

    components: RecommendationComponents

    effective_weights: RecommendationWeights

    contributions: RecommendationContributions

    recommendation_score: UnitScore
    preference_match: PreferenceMatchExplanation | None = None

    explanation: list[str] = Field(
        default_factory=list,
    )


class RecommendationResponse(BaseModel):
    """Complete context-aware recommendation response."""

    query_asset_id: AssetID | None = None

    query: str | None = None

    target_scene: SceneLabel | None = None
    context_matching_mode: ContextMatchingMode = "exact"

    requested_weights: RecommendationWeights
    preference_profile_id: UUID | None = None

    preference_profile_name: str | None = None

    preference_missing_policy: PreferenceMissingPolicy = "strict"

    personalization_active: bool = False

    aesthetic_model_name: NonEmptyString

    aesthetic_model_version: NonEmptyString

    missing_prediction_policy: MissingPredictionPolicy

    candidate_count: int = Field(ge=0)

    candidates_with_predictions: int = Field(ge=0)

    candidates_without_predictions: int = Field(ge=0)

    excluded_candidates: int = Field(
        default=0,
        ge=0,
    )

    count: int = Field(ge=0)

    results: list[RecommendationResult] = Field(
        default_factory=list,
    )

    retrieval_latency_ms: NonNegativeScore = 0.0

    metadata_latency_ms: NonNegativeScore = 0.0

    reranking_latency_ms: NonNegativeScore = 0.0

    total_latency_ms: NonNegativeScore = 0.0

    @model_validator(mode="after")
    def validate_counts(self):
        """Ensure response counters are consistent."""
        prediction_count = (
            self.candidates_with_predictions + self.candidates_without_predictions
        )

        if prediction_count != self.candidate_count:
            raise ValueError(
                "Prediction coverage counts must equal the candidate count."
            )

        if self.excluded_candidates > self.candidate_count:
            raise ValueError("Excluded candidates cannot exceed the candidate count.")

        if self.count != len(self.results):
            raise ValueError(
                "Result count must equal the number of recommendation results."
            )

        available_candidates = self.candidate_count - self.excluded_candidates

        if self.count > available_candidates:
            raise ValueError("Result count cannot exceed available candidates.")

        return self
