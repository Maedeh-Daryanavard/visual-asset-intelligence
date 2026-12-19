"""Audit recorded recommendation scores and explain within-response differences.

This layer explains the numerical ranking function, not the underlying
vision model or human judgments. It never calls retrieval or inference.
"""

import math
from dataclasses import asdict, dataclass
from typing import Any

from visual_asset_intelligence.recommendation.context import (
    calculate_context_compatibility,
)
from visual_asset_intelligence.recommendation.missing import (
    resolve_missing_predictions,
)
from visual_asset_intelligence.recommendation.normalization import (
    normalize_aesthetic_score,
)
from visual_asset_intelligence.recommendation.personalized_missing import (
    resolve_personalized_missing,
)
from visual_asset_intelligence.recommendation.preference_matching import (
    calculate_preference_match,
)
from visual_asset_intelligence.schemas.preferences import PreferenceProfile
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationResponse,
    RecommendationResult,
)

METHOD = "exact_additive_ranking_v1"
TOLERANCE = 1e-8
CRITERIA = ("retrieval", "aesthetic", "context", "preference")


@dataclass(frozen=True)
class CriterionAttribution:
    """One realized contribution after missing-data handling."""

    name: str
    score: float | None
    requested_weight: float
    effective_weight: float
    contribution: float
    active: bool
    available: bool


@dataclass(frozen=True)
class AttributeAttribution:
    """One active preference and its share of the actual ranking score."""

    attribute_name: str
    raw_score: float | None
    normalized_score: float | None
    target: float
    importance: float
    similarity: float | None
    effective_attribute_weight: float
    preference_contribution: float
    ranking_contribution: float
    gap_to_target: float | None
    available: bool


@dataclass(frozen=True)
class AssetAttribution:
    """Validated numerical explanation of a returned candidate."""

    asset_id: str
    filename: str
    rank: int
    retrieval_rank: int
    rank_change: int
    score: float
    reconstructed_score: float
    score_residual: float
    missing_components: tuple[str, ...]
    decision_reason: str | None
    aesthetic_model_name: str | None
    aesthetic_model_version: str | None
    criteria: tuple[CriterionAttribution, ...]
    preference_score: float | None
    preference_coverage: float | None
    preference_missing_attributes: tuple[str, ...]
    attributes: tuple[AttributeAttribution, ...]


def _equal(actual: float | None, expected: float | None, label: str) -> None:
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError(f"{label}: unavailable value mismatch.")
    elif not math.isclose(actual, expected, rel_tol=0.0, abs_tol=TOLERANCE):
        raise ValueError(f"{label}: inconsistent recorded value.")


def _preference_attribution(
    item: RecommendationResult,
    response: RecommendationResponse,
) -> tuple[AttributeAttribution, ...]:
    match = item.preference_match
    if not response.personalization_active:
        if match is not None or item.components.preference is not None:
            raise ValueError("Unexpected preference evidence without personalization.")
        return ()
    if match is None:
        raise ValueError("Missing preference evidence for personalized result.")
    if match.policy != response.preference_missing_policy:
        raise ValueError("Preference missing-data policy differs from response.")

    # The response exposes only active preferences. Reconstruct the recorded
    # matching function from their raw predictions and explicit targets.
    if not 1 <= len(match.matches) <= 11:
        raise ValueError("Invalid active preference count.")
    if any(attribute.importance <= 0 for attribute in match.matches):
        raise ValueError("Recorded preference must have positive importance.")
    profile = PreferenceProfile(
        name="Recorded active preferences",
        preferences=[
            {
                "attribute_name": attribute.attribute_name,
                "target": attribute.target,
                "importance": attribute.importance,
            }
            for attribute in match.matches
        ],
    )
    scores = {
        attribute.attribute_name: attribute.raw_score
        for attribute in match.matches
        if attribute.raw_score is not None
    }
    expected = calculate_preference_match(scores, profile, policy=match.policy)
    _equal(match.score, expected.score, "Preference score")
    _equal(item.components.preference, expected.score, "Preference component")
    _equal(match.coverage, expected.coverage, "Preference coverage")
    if (
        match.active_attributes != expected.active_attributes
        or match.matched_attributes != expected.matched_attributes
        or tuple(match.missing_attributes) != expected.missing_attributes
    ):
        raise ValueError("Inconsistent preference availability/counts.")

    # Only covered attributes contribute to available-only matching. Under
    # strict missing-data handling no preference score is available at all.
    denominator = math.fsum(
        attribute.importance for attribute in expected.matches if attribute.available
    )
    weight = item.effective_weights.preference
    rows = []
    for recorded, calculated in zip(match.matches, expected.matches, strict=True):
        if recorded.available != calculated.available:
            raise ValueError("Attribute availability differs from raw evidence.")
        _equal(recorded.normalized_score, calculated.normalized_score, "Normalization")
        _equal(recorded.similarity, calculated.similarity, "Preference similarity")
        _equal(recorded.contribution, calculated.contribution, "Attribute contribution")
        ranking_contribution = weight * calculated.contribution
        _equal(
            recorded.ranking_contribution,
            ranking_contribution,
            "Attribute ranking contribution",
        )
        alpha = (
            weight * calculated.importance / denominator
            if expected.score is not None and calculated.available
            else 0.0
        )
        rows.append(
            AttributeAttribution(
                attribute_name=calculated.attribute_name,
                raw_score=calculated.raw_score,
                normalized_score=calculated.normalized_score,
                target=calculated.target,
                importance=calculated.importance,
                similarity=calculated.similarity,
                effective_attribute_weight=alpha,
                preference_contribution=calculated.contribution,
                ranking_contribution=ranking_contribution,
                gap_to_target=(
                    calculated.target - calculated.normalized_score
                    if calculated.normalized_score is not None
                    else None
                ),
                available=calculated.available,
            )
        )
    _equal(
        math.fsum(row.ranking_contribution for row in rows),
        item.contributions.preference,
        "Sum of attribute ranking contributions",
    )
    _equal(
        math.fsum(row.effective_attribute_weight for row in rows),
        weight,
        "Sum of effective preference attribute weights",
    )
    return tuple(rows)


def _audit_item(
    item: RecommendationResult, response: RecommendationResponse
) -> AssetAttribution:
    # Validate context and aesthetic normalization from recorded inputs.
    expected_aesthetic = (
        normalize_aesthetic_score(item.overall_aesthetic_score)
        if item.overall_aesthetic_score is not None
        else None
    )
    _equal(item.components.aesthetic, expected_aesthetic, "Aesthetic component")
    expected_context = calculate_context_compatibility(
        target_scene=response.target_scene,
        predicted_scene=item.scene_label,
        scene_confidence=item.scene_confidence,
        mode=response.context_matching_mode,
    )
    _equal(item.components.context, expected_context, "Context component")
    if item.aesthetic_prediction_available:
        if (
            item.aesthetic_model_name != response.aesthetic_model_name
            or item.aesthetic_model_version != response.aesthetic_model_version
        ):
            raise ValueError("Asset prediction provenance differs from response.")
    elif any(
        value is not None
        for value in (
            item.overall_aesthetic_score,
            item.scene_label,
            item.scene_confidence,
            item.aesthetic_model_name,
            item.aesthetic_model_version,
        )
    ):
        raise ValueError("Prediction metadata present for unavailable prediction.")

    attributes = _preference_attribution(item, response)
    if not item.aesthetic_prediction_available and any(
        row.available for row in attributes
    ):
        raise ValueError("Attribute prediction present for unavailable prediction.")

    # Reuse the production missing-data policy rather than inventing
    # substitute values or normalizing the requested weights independently.
    options = {
        "aesthetic_available": item.components.aesthetic is not None,
        "context_available": item.components.context is not None,
        "context_active": response.target_scene is not None,
        "policy": response.missing_prediction_policy,
    }
    if response.personalization_active:
        decision = resolve_personalized_missing(
            response.requested_weights,
            preference_available=item.components.preference is not None,
            **options,
        )
    else:
        decision = resolve_missing_predictions(response.requested_weights, **options)
    if decision.excluded or decision.effective_weights is None:
        raise ValueError("Recorded result violates its missing-data policy.")

    criteria = []
    for name in CRITERIA:
        score = getattr(item.components, name)
        weight = getattr(item.effective_weights, name)
        _equal(weight, getattr(decision.effective_weights, name), "Effective weight")
        if score is None and weight > 0:
            raise ValueError(f"Missing {name} has a positive effective weight.")
        contribution = weight * score if score is not None else 0.0
        _equal(getattr(item.contributions, name), contribution, f"{name} contribution")
        criteria.append(
            CriterionAttribution(
                name=name,
                score=score,
                requested_weight=getattr(response.requested_weights, name),
                effective_weight=weight,
                contribution=contribution,
                active=weight > 0,
                available=score is not None,
            )
        )
    _equal(
        math.fsum(row.effective_weight for row in criteria), 1.0, "Effective weight sum"
    )
    reconstructed = math.fsum(row.contribution for row in criteria)
    _equal(item.recommendation_score, reconstructed, "Final recommendation score")
    match = item.preference_match
    return AssetAttribution(
        asset_id=item.asset_id,
        filename=item.filename,
        rank=item.rank,
        retrieval_rank=item.retrieval_rank,
        rank_change=item.retrieval_rank - item.rank,
        score=item.recommendation_score,
        reconstructed_score=reconstructed,
        score_residual=item.recommendation_score - reconstructed,
        missing_components=decision.missing_components,
        decision_reason=decision.reason,
        aesthetic_model_name=item.aesthetic_model_name,
        aesthetic_model_version=item.aesthetic_model_version,
        criteria=tuple(criteria),
        preference_score=match.score if match is not None else None,
        preference_coverage=match.coverage if match is not None else None,
        preference_missing_attributes=(
            tuple(match.missing_attributes) if match is not None else ()
        ),
        attributes=attributes,
    )


def _compare_assets(
    first: AssetAttribution, second: AssetAttribution
) -> dict[str, Any]:
    """Explain a difference between two candidates from the SAME response.

    The terms are observed weighted contribution differences, not effects
    of interventions. They allow different realized effective weights.
    """
    if first.asset_id == second.asset_id:
        raise ValueError("Choose two distinct assets.")
    differences = [
        {
            "criterion": left.name,
            "delta": left.contribution - right.contribution,
            "effective_weight_delta": left.effective_weight - right.effective_weight,
        }
        for left, right in zip(first.criteria, second.criteria, strict=True)
    ]
    gap = first.score - second.score
    _equal(math.fsum(row["delta"] for row in differences), gap, "Pairwise score gap")
    first_attrs = {row.attribute_name: row for row in first.attributes}
    second_attrs = {row.attribute_name: row for row in second.attributes}
    if set(first_attrs) != set(second_attrs):
        raise ValueError("Cannot compare different active preference sets.")
    attr_deltas = []
    for name in sorted(first_attrs):
        left, right = first_attrs[name], second_attrs[name]
        _equal(left.target, right.target, "Pairwise preference target")
        _equal(left.importance, right.importance, "Pairwise preference importance")
        attr_deltas.append(
            {
                "attribute_name": name,
                "delta": left.ranking_contribution - right.ranking_contribution,
            }
        )
    pref_delta = differences[-1]["delta"]
    _equal(
        math.fsum(row["delta"] for row in attr_deltas),
        pref_delta,
        "Pairwise preference gap",
    )
    if first.score != second.score:
        ordering = "score"
    elif first.retrieval_rank != second.retrieval_rank:
        ordering = "retrieval_rank_tie_break"
    else:
        ordering = "asset_id_tie_break"
    return {
        "first_asset_id": first.asset_id,
        "second_asset_id": second.asset_id,
        "first_rank": first.rank,
        "second_rank": second.rank,
        "score_delta": gap,
        "ordering_basis": ordering,
        "same_effective_weights": all(
            abs(row["effective_weight_delta"]) <= TOLERANCE for row in differences
        ),
        "criterion_deltas": differences,
        "attribute_deltas": attr_deltas,
    }


def audit_response(
    response: RecommendationResponse,
    *,
    compare_ranks: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Validate a complete recorded response and return read-only evidence."""
    # Defend against mutated or model_construct()-created Pydantic objects.
    response = RecommendationResponse.model_validate(response.model_dump())
    if response.personalization_active != (response.requested_weights.preference > 0):
        raise ValueError("Personalization flag differs from requested weights.")
    if (
        response.count != len(response.results)
        or (
            response.candidates_with_predictions
            + response.candidates_without_predictions
            != response.candidate_count
        )
        or response.count + response.excluded_candidates > response.candidate_count
        or response.candidate_count > 100
    ):
        raise ValueError("Inconsistent candidate counts.")
    returned_with_predictions = sum(
        item.aesthetic_prediction_available for item in response.results
    )
    if (
        returned_with_predictions > response.candidates_with_predictions
        or response.count - returned_with_predictions
        > response.candidates_without_predictions
    ):
        raise ValueError("Returned predictions exceed reported catalog coverage.")
    if len({item.asset_id for item in response.results}) != response.count:
        raise ValueError("Duplicate result asset IDs.")
    if len({item.retrieval_rank for item in response.results}) != response.count:
        raise ValueError("Duplicate retrieval ranks.")
    if [item.rank for item in response.results] != list(range(1, response.count + 1)):
        raise ValueError("Results must have contiguous recommendation ranks.")
    if any(item.retrieval_rank > response.candidate_count for item in response.results):
        raise ValueError("Retrieval rank exceeds reported candidate count.")

    def ordering(item):
        return (-item.recommendation_score, item.retrieval_rank, item.asset_id)

    if response.results != sorted(response.results, key=ordering):
        raise ValueError("Recorded result order differs from ranking tie-break policy.")

    assets = [_audit_item(item, response) for item in response.results]

    def signature(asset):
        return tuple(
            sorted(
                (row.attribute_name, row.target, row.importance)
                for row in asset.attributes
            )
        )

    if assets:
        expected_signature = signature(assets[0])
        if any(signature(asset) != expected_signature for asset in assets[1:]):
            raise ValueError("Active preference profile changed within response.")
    pair = None
    if compare_ranks is None and len(assets) >= 2:
        compare_ranks = (1, 2)
    if compare_ranks is not None:
        first, second = compare_ranks
        if first == second or not all(
            isinstance(rank, int)
            and not isinstance(rank, bool)
            and 1 <= rank <= len(assets)
            for rank in (first, second)
        ):
            raise ValueError("Comparison ranks must be distinct returned ranks.")
        pair = _compare_assets(assets[first - 1], assets[second - 1])
    return {
        "schema_version": 1,
        "method": METHOD,
        "scope": "returned_recommendation_results",
        "status": "passed",
        "absolute_tolerance": TOLERANCE,
        "provenance": {
            "aesthetic_model_name": response.aesthetic_model_name,
            "aesthetic_model_version": response.aesthetic_model_version,
            "target_scene": response.target_scene,
            "context_matching_mode": response.context_matching_mode,
            "personalization_active": response.personalization_active,
            "missing_prediction_policy": response.missing_prediction_policy,
            "preference_missing_policy": response.preference_missing_policy,
        },
        "candidate_count": response.candidate_count,
        "excluded_candidates": response.excluded_candidates,
        "audited_results": len(assets),
        "max_absolute_score_residual": max(
            (abs(asset.score_residual) for asset in assets), default=0.0
        ),
        "assets": [asdict(asset) for asset in assets],
        "comparison": pair,
    }
