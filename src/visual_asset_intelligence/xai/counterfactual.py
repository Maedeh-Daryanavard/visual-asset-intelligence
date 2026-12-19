"""Read-only what-if reranking and bounded one-feature counterfactuals."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from visual_asset_intelligence.recommendation.attribute_normalization import (
    ATTRIBUTE_RANGES,
    normalize_attribute_score,
)
from visual_asset_intelligence.recommendation.context import (
    calculate_context_compatibility,
)
from visual_asset_intelligence.recommendation.missing import resolve_missing_predictions
from visual_asset_intelligence.recommendation.personalized_missing import (
    resolve_personalized_missing,
)
from visual_asset_intelligence.recommendation.personalized_scoring import (
    calculate_personalized_score,
)
from visual_asset_intelligence.recommendation.preference_matching import (
    calculate_preference_match,
)
from visual_asset_intelligence.schemas.preferences import (
    AttributeName,
    PreferenceProfile,
)
from visual_asset_intelligence.schemas.recommendation import (
    ContextMatchingMode,
    RecommendationResponse,
    RecommendationWeights,
    SceneLabel,
    UnitScore,
)
from visual_asset_intelligence.xai.ranking import CRITERIA, TOLERANCE, audit_response

Criterion = Literal["retrieval", "aesthetic", "context", "preference"]
METHOD = "recorded_candidate_what_if_v1"
GRID_STEP = 0.001


class AssetHypothesis(BaseModel):
    """Hypothetical normalized scores of one originally returned asset."""

    model_config = ConfigDict(extra="forbid", strict=True)
    rank: int = Field(ge=1, le=100)
    aesthetic: UnitScore | None = None
    attributes: dict[AttributeName, UnitScore] = Field(default_factory=dict)


class Scenario(BaseModel):
    """All changes are temporary; only captured evidence can be reused."""

    model_config = ConfigDict(extra="forbid", strict=True)
    weights: dict[Criterion, UnitScore] | None = None
    target_scene: SceneLabel | None = None
    context_matching_mode: ContextMatchingMode | None = None
    preference_targets: dict[AttributeName, UnitScore] = Field(default_factory=dict)
    preference_importance: dict[AttributeName, UnitScore] = Field(default_factory=dict)
    hypotheses: list[AssetHypothesis] = Field(default_factory=list, max_length=100)


class Goal(BaseModel):
    """Find a one-feature change on a fixed normalized grid."""

    model_config = ConfigDict(extra="forbid", strict=True)
    asset_rank: int = Field(ge=1, le=100)
    desired_rank: int = Field(ge=1, le=100)
    feature: Literal["aesthetic"] | AttributeName = "aesthetic"


def _settings(response, audit, scenario):
    if scenario.weights is None:
        weights = response.requested_weights
    else:
        if set(scenario.weights) != set(CRITERIA):
            raise ValueError("Provide all four requested weights explicitly.")
        weights = RecommendationWeights(**scenario.weights)
    target = (
        scenario.target_scene
        if "target_scene" in scenario.model_fields_set
        else response.target_scene
    )
    mode = scenario.context_matching_mode or response.context_matching_mode
    captured = {row["attribute_name"]: row for row in audit["assets"][0]["attributes"]}
    changed = set(scenario.preference_importance) | set(scenario.preference_targets)
    if changed - captured.keys():
        raise ValueError("Cannot introduce preferences not captured in the response.")
    if weights.preference > 0 and not captured:
        raise ValueError(
            "Cannot activate personalization without captured profile data."
        )
    profile = None
    if captured:
        profile = PreferenceProfile(
            name="Hypothetical captured preferences",
            preferences=[
                {
                    "attribute_name": name,
                    "target": scenario.preference_targets.get(name, row["target"]),
                    "importance": scenario.preference_importance.get(
                        name, row["importance"]
                    ),
                }
                for name, row in captured.items()
            ],
        )
    active_total = weights.retrieval + weights.aesthetic + weights.preference
    if target is not None:
        active_total += weights.context
    if active_total <= 0:
        raise ValueError("At least one active weighted criterion is required.")
    return weights, target, mode, profile


def _hypotheses(audit, scenario):
    rows = {row["rank"]: row for row in audit["assets"]}
    result = {}
    for hypothesis in scenario.hypotheses:
        if hypothesis.rank not in rows or hypothesis.rank in result:
            raise ValueError("Hypotheses must identify distinct returned ranks.")
        row = rows[hypothesis.rank]
        if hypothesis.aesthetic is not None and row["criteria"][1]["score"] is None:
            raise ValueError("Cannot invent a missing aesthetic prediction.")
        captured = {item["attribute_name"]: item for item in row["attributes"]}
        for name in hypothesis.attributes:
            if name not in captured or captured[name]["raw_score"] is None:
                raise ValueError(
                    f"Cannot invent missing or uncaptured attribute: {name}"
                )
        result[hypothesis.rank] = hypothesis
    return result


def _native(attribute, normalized):
    lower, upper = ATTRIBUTE_RANGES[attribute]
    return lower + (upper - lower) * normalized


def _score(item, audited, response, settings, hypothesis=None):
    weights, target, mode, profile = settings
    retrieval = audited["criteria"][0]["score"]
    aesthetic = audited["criteria"][1]["score"]
    raw_attributes = {
        row["attribute_name"]: row["raw_score"]
        for row in audited["attributes"]
        if row["raw_score"] is not None
    }
    if hypothesis is not None:
        if hypothesis.aesthetic is not None:
            aesthetic = hypothesis.aesthetic
        for attribute, value in hypothesis.attributes.items():
            raw_attributes[attribute] = _native(attribute, value)
    context = calculate_context_compatibility(
        target, item.scene_label, item.scene_confidence, mode
    )
    preference = None
    match = None
    if weights.preference > 0:
        match = calculate_preference_match(
            raw_attributes, profile, policy=response.preference_missing_policy
        )
        preference = match.score
    options = {
        "aesthetic_available": aesthetic is not None,
        "context_available": context is not None,
        "context_active": target is not None,
        "policy": response.missing_prediction_policy,
    }
    if weights.preference > 0:
        decision = resolve_personalized_missing(
            weights, preference_available=preference is not None, **options
        )
    else:
        decision = resolve_missing_predictions(weights, **options)
    components = {
        "retrieval": retrieval,
        "aesthetic": aesthetic,
        "context": context,
        "preference": preference,
    }
    result = {
        "asset_id": item.asset_id,
        "filename": item.filename,
        "original_rank": item.rank,
        "retrieval_rank": item.retrieval_rank,
        "original_score": item.recommendation_score,
        "components": components,
        "effective_weights": None,
        "contributions": None,
        "score": None,
        "rank": None,
        "score_delta": None,
        "rank_improvement": None,
        "decision_reason": decision.reason,
        "missing_components": list(decision.missing_components),
        "excluded": decision.excluded,
        "preference_coverage": match.coverage if match is not None else None,
    }
    if decision.excluded:
        return result
    effective = decision.effective_weights
    if effective is None:
        raise ValueError("Included item has no effective weights.")
    score = calculate_personalized_score(
        retrieval_score=retrieval,
        aesthetic_score=aesthetic,
        context_score=context,
        preference_score=preference,
        weights=effective,
    )
    result.update(
        effective_weights=effective.model_dump(),
        contributions={
            name: getattr(score, f"{name}_contribution") for name in CRITERIA
        },
        score=score.final_score,
        score_delta=score.final_score - item.recommendation_score,
    )
    return result


def _order_key(row):
    return (-row["score"], row["retrieval_rank"], row["asset_id"])


def _rank(rows):
    included = sorted((row for row in rows if not row["excluded"]), key=_order_key)
    for index, row in enumerate(included, 1):
        row["rank"] = index
        row["rank_improvement"] = row["original_rank"] - index
    return included + sorted(
        (row for row in rows if row["excluded"]), key=lambda row: row["original_rank"]
    )


def _prepare(response):
    response = RecommendationResponse.model_validate(response.model_dump())
    audit = audit_response(response)
    if not audit["assets"]:
        raise ValueError("At least one recorded recommendation is required.")
    settings = _settings(response, audit, Scenario())
    baseline = _rank(
        [
            _score(item, row, response, settings)
            for item, row in zip(response.results, audit["assets"], strict=True)
        ]
    )
    maximum = 0.0
    for row in baseline:
        if row["excluded"] or row["rank"] != row["original_rank"]:
            raise ValueError("Baseline replay does not reproduce recorded ordering.")
        residual = abs(row["score_delta"])
        maximum = max(maximum, residual)
        if residual > TOLERANCE:
            raise ValueError("Baseline replay does not reproduce recorded score.")
    return response, audit, settings, baseline, maximum


def simulate(response: RecommendationResponse, scenario: Scenario) -> dict:
    """Replay the recorded candidate pool using production ranking primitives."""
    scenario = Scenario.model_validate(
        scenario.model_dump(exclude_unset=True), strict=True
    )
    response, audit, _, _, residual = _prepare(response)
    settings = _settings(response, audit, scenario)
    hypotheses = _hypotheses(audit, scenario)
    rows = _rank(
        [
            _score(item, row, response, settings, hypotheses.get(item.rank))
            for item, row in zip(response.results, audit["assets"], strict=True)
        ]
    )
    weights, target, mode, profile = settings
    return {
        "schema_version": 1,
        "method": METHOD,
        "status": "completed",
        "scope": "recorded_returned_candidates_only",
        "original_candidate_count": response.candidate_count,
        "simulated_candidate_count": len(rows),
        "unobserved_candidate_count": response.candidate_count - len(rows),
        "original_excluded_count": response.excluded_candidates,
        "baseline_max_score_residual": residual,
        "provenance": audit["provenance"],
        "scenario": scenario.model_dump(exclude_unset=True),
        "requested_weights": weights.model_dump(),
        "target_scene": target,
        "context_matching_mode": mode,
        "preference_profile": profile.model_dump() if profile is not None else None,
        "included_count": sum(not row["excluded"] for row in rows),
        "excluded_count": sum(row["excluded"] for row in rows),
        "results": rows,
    }


def find_counterfactual(response: RecommendationResponse, goal: Goal) -> dict:
    """Find the smallest sufficient grid step, holding all other inputs fixed.

    Search against the original response, not an already modified scenario.
    """
    goal = Goal.model_validate(goal.model_dump(), strict=True)
    response, audit, settings, baseline, residual = _prepare(response)
    if max(goal.asset_rank, goal.desired_rank) > len(baseline):
        raise ValueError("Goal ranks must be within the recorded returned set.")
    item = response.results[goal.asset_rank - 1]
    row = audit["assets"][goal.asset_rank - 1]
    start_row = baseline[goal.asset_rank - 1]
    feature = goal.feature
    if feature == "aesthetic":
        start = row["criteria"][1]["score"]
        endpoint = 1.0
    else:
        attrs = {entry["attribute_name"]: entry for entry in row["attributes"]}
        if feature not in attrs or attrs[feature]["raw_score"] is None:
            raise ValueError("Counterfactual attribute is missing or uncaptured.")
        attr = attrs[feature]
        start = normalize_attribute_score(feature, attr["raw_score"])
        endpoint = attr["target"]
    if start is None:
        raise ValueError("Counterfactual feature is unavailable.")
    competitors = [entry for entry in baseline if entry["asset_id"] != item.asset_id]
    steps = math.ceil(abs(endpoint - start) / GRID_STEP)

    def evaluate(step):
        # Start is exactly the recorded prediction, even when native raw score
        # was clipped by normalization. Positive steps move toward the endpoint.
        if step == 0:
            return dict(start_row), start
        sign = 1 if endpoint >= start else -1
        value = start + sign * min(abs(endpoint - start), step * GRID_STEP)
        value = min(1.0, max(0.0, value))
        hypothesis_data = {"rank": item.rank}
        if feature == "aesthetic":
            hypothesis_data["aesthetic"] = value
        else:
            hypothesis_data["attributes"] = {feature: value}
        hypothesis = AssetHypothesis.model_validate(hypothesis_data)
        changed = _score(item, row, response, settings, hypothesis)
        if not changed["excluded"]:
            changed["rank"] = 1 + sum(
                _order_key(other) < _order_key(changed) for other in competitors
            )
            changed["rank_improvement"] = item.rank - changed["rank"]
        return changed, value

    def successful(candidate):
        return candidate["rank"] is not None and candidate["rank"] <= goal.desired_rank

    best, best_value = evaluate(steps)
    previous = None
    if successful(start_row):
        status, chosen, chosen_value, chosen_step = (
            "already_satisfied",
            start_row,
            start,
            0,
        )
    elif not successful(best):
        status, chosen, chosen_value, chosen_step = "unreachable", None, None, None
    else:
        # Moving toward an existing preference target or increasing aesthetic
        # score monotonically increases the fixed-policy candidate score.
        lo, hi = 1, steps
        while lo < hi:
            mid = (lo + hi) // 2
            candidate, _ = evaluate(mid)
            if successful(candidate):
                hi = mid
            else:
                lo = mid + 1
        chosen, chosen_value = evaluate(lo)
        prior, prior_value = evaluate(lo - 1)
        if not successful(chosen) or successful(prior):
            raise ValueError("Counterfactual boundary verification failed.")
        previous = {"step": lo - 1, "value": prior_value, "rank": prior["rank"]}
        status, chosen_step = "found", lo
    return {
        "schema_version": 1,
        "method": "minimal_one_feature_grid_counterfactual_v1",
        "scope": "recorded_returned_candidates_only",
        "original_candidate_count": response.candidate_count,
        "simulated_candidate_count": len(baseline),
        "unobserved_candidate_count": response.candidate_count - len(baseline),
        "provenance": audit["provenance"],
        "baseline_max_score_residual": residual,
        "status": status,
        "asset_id": item.asset_id,
        "filename": item.filename,
        "goal": goal.model_dump(),
        "grid_step": GRID_STEP,
        "initial_feature_value": start,
        "endpoint_feature_value": endpoint,
        "initial_score": start_row["score"],
        "initial_rank": item.rank,
        "endpoint_score": best["score"],
        "endpoint_rank": best["rank"],
        "minimum_steps": chosen_step,
        "hypothetical_feature_value": chosen_value,
        "normalized_change": (
            chosen_value - start if chosen_value is not None else None
        ),
        "previous_grid_point": previous,
        "counterfactual": chosen,
    }
