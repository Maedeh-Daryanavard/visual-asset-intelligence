"""Deterministic explanations for recommendation ranking."""

import math
from dataclasses import dataclass

from visual_asset_intelligence.recommendation.policy_ranking import (
    CandidateRankingOutcome,
)
from visual_asset_intelligence.schemas.recommendation import (
    SceneLabel,
)


@dataclass(frozen=True)
class CriterionExplanation:
    """Explain one ranking criterion."""

    name: str
    score: float | None
    effective_weight: float
    contribution: float
    contribution_share: float
    available: bool
    active: bool


@dataclass(frozen=True)
class RankingExplanation:
    """Structured explanation of a recommended asset."""

    asset_id: str
    filename: str
    retrieval_rank: int
    recommendation_rank: int
    rank_change: int

    final_score: float
    dominant_criterion: str | None

    predicted_scene: str | None
    target_scene: str | None
    scene_confidence: float | None

    criteria: tuple[CriterionExplanation, ...]

    missing_components: tuple[str, ...]
    weights_redistributed: bool
    decision_reason: str | None

    reasons: tuple[str, ...]
    summary: str


@dataclass(frozen=True)
class ExclusionExplanation:
    """Explain why a candidate was excluded."""

    asset_id: str
    filename: str
    retrieval_rank: int
    missing_components: tuple[str, ...]
    reason: str
    summary: str


def build_criterion_explanation(
    *,
    name: str,
    score: float | None,
    weight: float,
    contribution: float,
    final_score: float,
) -> CriterionExplanation:
    """Describe a criterion's contribution to ranking."""

    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Invalid criterion weight.")

    if score is not None:
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid criterion score.")

    if not math.isfinite(contribution) or not 0 <= contribution <= 1:
        raise ValueError("Invalid criterion contribution.")

    if not math.isfinite(final_score) or not 0 <= final_score <= 1:
        raise ValueError("Invalid final score.")

    expected = weight * (score if score is not None else 0.0)

    if score is None and weight > 0:
        raise ValueError("Missing score cannot have a positive weight.")

    if not math.isclose(
        contribution,
        expected,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise ValueError("Contribution does not match score and weight.")

    if contribution > final_score + 1e-8:
        raise ValueError("Contribution cannot exceed the final score.")

    share = min(1.0, contribution / final_score) if final_score > 0 else 0.0

    return CriterionExplanation(
        name=name,
        score=score,
        effective_weight=weight,
        contribution=contribution,
        contribution_share=share,
        available=score is not None,
        active=weight > 0,
    )


def explain_ranking(
    outcome: CandidateRankingOutcome,
    *,
    recommendation_rank: int,
    target_scene: SceneLabel | None = None,
) -> RankingExplanation:
    """Generate an explanation for an included candidate."""

    if (
        isinstance(recommendation_rank, bool)
        or not isinstance(recommendation_rank, int)
        or recommendation_rank < 1
    ):
        raise ValueError("Recommendation rank must be a positive integer.")

    if outcome.decision.excluded or outcome.ranked is None:
        raise ValueError("Cannot explain ranking for an excluded candidate.")

    ranked = outcome.ranked
    candidate = outcome.candidate
    weights = ranked.effective_weights

    criteria = (
        build_criterion_explanation(
            name="retrieval",
            score=ranked.retrieval_score,
            weight=weights.retrieval,
            contribution=ranked.retrieval_contribution,
            final_score=ranked.final_score,
        ),
        build_criterion_explanation(
            name="aesthetic",
            score=ranked.aesthetic_score,
            weight=weights.aesthetic,
            contribution=ranked.aesthetic_contribution,
            final_score=ranked.final_score,
        ),
        build_criterion_explanation(
            name="context",
            score=ranked.context_score,
            weight=weights.context,
            contribution=ranked.context_contribution,
            final_score=ranked.final_score,
        ),
    )

    contribution_sum = math.fsum(item.contribution for item in criteria)

    if not math.isclose(
        contribution_sum,
        ranked.final_score,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise ValueError("Contributions do not sum to the final score.")

    dominant = max(
        criteria,
        key=lambda item: item.contribution,
    )

    dominant_criterion = dominant.name if dominant.contribution > 0 else None

    rank_change = candidate.retrieval_rank - recommendation_rank

    reasons = []

    if weights.retrieval > 0:
        reasons.append(f"Normalized retrieval score: {ranked.retrieval_score:.4f}.")

    if weights.aesthetic > 0 and ranked.aesthetic_score is not None:
        reasons.append(f"Normalized aesthetic score: {ranked.aesthetic_score:.4f}.")

    if (
        weights.context > 0
        and target_scene is not None
        and ranked.context_score is not None
    ):
        if candidate.scene_label == target_scene:
            reasons.append(
                f"Predicted scene matches the requested {target_scene} context."
            )
        else:
            reasons.append(
                f"Predicted scene {candidate.scene_label} "
                f"does not match the requested "
                f"{target_scene} context."
            )

        reasons.append(f"Context compatibility score: {ranked.context_score:.4f}.")

    if dominant_criterion is not None:
        reasons.append(
            f"Largest score contribution: "
            f"{dominant_criterion} "
            f"({dominant.contribution:.4f})."
        )

    if rank_change > 0:
        reasons.append(
            f"Rank improved from {candidate.retrieval_rank} to {recommendation_rank}."
        )
    elif rank_change < 0:
        reasons.append(
            f"Rank decreased from {candidate.retrieval_rank} to {recommendation_rank}."
        )
    else:
        reasons.append("Retrieval rank was unchanged.")

    missing = outcome.decision.missing_components

    redistributed = outcome.decision.reason == "weights_redistributed"

    if missing:
        reasons.append("Missing active criteria: " + ", ".join(missing) + ".")

    if redistributed:
        reasons.append("Ranking weights were redistributed across available criteria.")
    elif outcome.decision.reason == "retrieval_only_fallback":
        reasons.append(
            "Ranking fell back to retrieval only "
            "because required prediction data was missing."
        )
    elif not missing:
        reasons.append("All required ranking criteria were available.")
    summary = (
        f"{candidate.filename} received a recommendation "
        f"score of {ranked.final_score:.4f}. " + " ".join(reasons)
    )

    return RankingExplanation(
        asset_id=candidate.asset_id,
        filename=candidate.filename,
        retrieval_rank=candidate.retrieval_rank,
        recommendation_rank=recommendation_rank,
        rank_change=rank_change,
        final_score=ranked.final_score,
        dominant_criterion=dominant_criterion,
        predicted_scene=candidate.scene_label,
        target_scene=target_scene,
        scene_confidence=candidate.scene_confidence,
        criteria=criteria,
        missing_components=missing,
        weights_redistributed=redistributed,
        decision_reason=outcome.decision.reason,
        reasons=tuple(reasons),
        summary=summary,
    )


def explain_exclusion(
    outcome: CandidateRankingOutcome,
) -> ExclusionExplanation:
    """Explain why a candidate was not ranked."""

    if not outcome.decision.excluded:
        raise ValueError("Candidate was not excluded.")

    candidate = outcome.candidate
    missing = outcome.decision.missing_components

    reason = outcome.decision.reason or "unspecified_exclusion"

    summary = (
        f"{candidate.filename} was excluded. "
        f"Reason: {reason}. "
        f"Missing criteria: "
        f"{', '.join(missing) or 'none'}."
    )

    return ExclusionExplanation(
        asset_id=candidate.asset_id,
        filename=candidate.filename,
        retrieval_rank=candidate.retrieval_rank,
        missing_components=missing,
        reason=reason,
        summary=summary,
    )
