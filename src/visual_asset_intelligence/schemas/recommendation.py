"""Schemas for context-aware visual asset recommendations."""

from typing import Annotated, Literal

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

    @model_validator(mode="after")
    def validate_weights(self):
        """Require at least one positive weight."""
        total = self.retrieval + self.aesthetic + self.context

        if total <= 0:
            raise ValueError("At least one recommendation weight must be positive.")

        return self


class RecommendationRequest(BaseModel):
    """Request for context-aware recommendation."""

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

    @model_validator(mode="after")
    def validate_request(self):
        """Validate candidate pool and active criteria."""
        if self.top_k > self.retrieval.top_k:
            raise ValueError(
                "Recommendation top_k cannot exceed the retrieval candidate pool."
            )

        active_weight = self.weights.retrieval + self.weights.aesthetic

        if self.target_scene is not None:
            active_weight += self.weights.context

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


class RecommendationContributions(BaseModel):
    """Weighted contributions to the final score."""

    retrieval: UnitScore = 0.0

    aesthetic: UnitScore = 0.0

    context: UnitScore = 0.0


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
