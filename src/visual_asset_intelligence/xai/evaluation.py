"""Numerical evaluation of recorded ranking explanations, without model inference."""

import math
from collections import Counter
from time import perf_counter

from visual_asset_intelligence.xai.counterfactual import (
    GRID_STEP,
    AssetHypothesis,
    Goal,
    Scenario,
    find_counterfactual,
    simulate,
)
from visual_asset_intelligence.xai.ranking import TOLERANCE, audit_response
from visual_asset_intelligence.xai.shapley import _require_comparable, explain_shap


def _check(actual, expected, label):
    if not math.isclose(actual, expected, abs_tol=TOLERANCE, rel_tol=0):
        raise ValueError(f"{label}: {actual} != {expected}")


def _values(report):
    result = {row["feature"]: row["shap_value"] for row in report["criteria"]}
    if report["preference"] is not None:
        result.update(
            {
                f"preference/{row['feature']}": row["shap_value"]
                for row in report["preference"]["attributes"]
            }
        )
    return result


def _check_shap(report):
    _check(
        report["baseline_score"]
        + math.fsum(row["shap_value"] for row in report["criteria"]),
        report["target"]["score"],
        "SHAP reconstruction",
    )
    rows = list(report["criteria"])
    if report["preference"] is not None:
        nested = report["preference"]
        _check(
            math.fsum(row["shap_value"] for row in nested["attributes"]),
            nested["parent_shap_value"],
            "Preference reconstruction",
        )
        rows.extend(nested["attributes"])
    for row in rows:
        _check(row["shap_value"], row["closed_form_value"], "Closed-form SHAP")


def evaluate_shap(response, target, assets):
    """Select same-policy references and distinguish ordering from sensitivity."""
    eligible, excluded = [], []
    for row in assets:
        if row["rank"] == target["rank"]:
            continue
        try:
            _require_comparable(target, row)
        except ValueError as exc:
            excluded.append({"rank": row["rank"], "reason": str(exc)})
        else:
            eligible.append(row["rank"])
    result = {
        "target_rank": target["rank"],
        "reference_ranks": eligible,
        "incompatible_references": excluded,
    }
    if not eligible:
        return {**result, "status": "no_comparable_reference"}

    def explain(ranks):
        report = explain_shap(
            response, target_rank=target["rank"], reference_ranks=ranks
        )
        _check_shap(report)
        return report

    start = perf_counter()
    full = explain(eligible)
    elapsed = (perf_counter() - start) * 1000
    reverse = explain(eligible[::-1])
    phi = _values(full)
    reverse_phi = _values(reverse)
    delta = max(abs(value - reverse_phi[key]) for key, value in phi.items())
    _check(delta, 0, "SHAP reference-order invariance")
    _check(full["baseline_score"], reverse["baseline_score"], "Baseline order")
    leave_one_out = []
    for omitted in eligible if len(eligible) > 1 else []:
        subset = [rank for rank in eligible if rank != omitted]
        report = explain(subset)
        leave_one_out.append(
            {
                "omitted_rank": omitted,
                "baseline_score": report["baseline_score"],
                "values": _values(report),
            }
        )
    sensitivity = (
        {
            key: max(abs(row["values"][key] - value) for row in leave_one_out)
            for key, value in phi.items()
        }
        if leave_one_out
        else None
    )
    return {
        **result,
        "status": "passed",
        "target_score": full["target"]["score"],
        "baseline_score": full["baseline_score"],
        "values": phi,
        "completeness_residual": abs(full["residual"]),
        "nested_residual": (
            abs(full["preference"]["residual"])
            if full["preference"] is not None
            else None
        ),
        "reference_order_max_delta": delta,
        "leave_one_out": leave_one_out,
        "max_leave_one_out_delta_by_feature": sensitivity,
        "explanation_ms": elapsed,
    }


def _replay(response, goal, value, initial):
    # Step zero must preserve the original raw attributes (which may be clipped).
    hypotheses = []
    if value != initial:
        kwargs = (
            {"aesthetic": value}
            if goal.feature == "aesthetic"
            else {"attributes": {goal.feature: value}}
        )
        hypotheses = [AssetHypothesis(rank=goal.asset_rank, **kwargs)]
    report = simulate(response, Scenario(hypotheses=hypotheses))
    return next(
        row for row in report["results"] if row["original_rank"] == goal.asset_rank
    )


def evaluate_goal(response, goal):
    start = perf_counter()
    result = find_counterfactual(response, goal)
    elapsed = (perf_counter() - start) * 1000
    initial = result["initial_feature_value"]
    end_value = result["endpoint_feature_value"]
    endpoint = _replay(response, goal, end_value, initial)

    def expected_value(step):
        direction = 1 if end_value >= initial else -1
        return initial + direction * min(abs(end_value - initial), step * GRID_STEP)

    if endpoint["rank"] != result["endpoint_rank"]:
        raise ValueError("Counterfactual endpoint rank differs on replay.")
    _check(endpoint["score"], result["endpoint_score"], "Endpoint score")
    state = result["status"]
    if state == "unreachable":
        if (
            goal.asset_rank <= goal.desired_rank
            or endpoint["rank"] <= goal.desired_rank
        ):
            raise ValueError("Reachable endpoint was reported as unreachable.")
    elif state in ("found", "already_satisfied"):
        candidate = _replay(
            response, goal, result["hypothetical_feature_value"], initial
        )
        if (
            candidate["rank"] != result["counterfactual"]["rank"]
            or candidate["rank"] > goal.desired_rank
        ):
            raise ValueError("Counterfactual does not satisfy its goal on replay.")
        _check(candidate["score"], result["counterfactual"]["score"], "Goal score")
        if state == "found":
            prior = result["previous_grid_point"]
            step = result["minimum_steps"]
            if not 1 <= step <= math.ceil(abs(end_value - initial) / GRID_STEP):
                raise ValueError("Invalid counterfactual grid index.")
            _check(result["hypothetical_feature_value"], expected_value(step), "Grid")
            _check(prior["value"], expected_value(step - 1), "Previous grid value")
            previous = _replay(response, goal, prior["value"], initial)
            if (
                previous["rank"] != prior["rank"]
                or previous["rank"] <= goal.desired_rank
                or prior["step"] != result["minimum_steps"] - 1
            ):
                raise ValueError("Counterfactual previous grid step is inconsistent.")
        elif result["minimum_steps"] != 0 or goal.asset_rank > goal.desired_rank:
            raise ValueError("Invalid already-satisfied result.")
    else:
        raise ValueError("Unknown counterfactual status.")
    return {**result, "replay_passed": True, "search_ms": elapsed}


def evaluate_ranking(response):
    """Audit every result and every eligible single-feature rank-one goal."""
    start = perf_counter()
    audit = audit_response(response)
    assets = audit["assets"]
    if not 1 <= len(assets) <= 21:
        raise ValueError("Evaluation requires 1–21 recorded returned candidates.")
    baseline = simulate(response, Scenario())
    shap = [evaluate_shap(response, row, assets) for row in assets]
    goals, unavailable = [], []
    for row in assets:
        features = [("aesthetic", row["criteria"][1]["score"])]
        features.extend(
            (attr["attribute_name"], attr["raw_score"])
            for attr in row["attributes"]
            if attr["importance"] > 0
        )
        for feature, value in features:
            if value is None:
                unavailable.append({"rank": row["rank"], "feature": feature})
                continue
            goals.append(
                evaluate_goal(
                    response,
                    Goal(asset_rank=row["rank"], desired_rank=1, feature=feature),
                )
            )
    states = Counter(row["status"] for row in goals)
    passed = [row for row in shap if row["status"] == "passed"]
    return {
        "status": "passed",
        "scope": "recorded_returned_candidates_only",
        "provenance": audit["provenance"],
        "candidate_count": audit["candidate_count"],
        "evaluated_candidates": len(assets),
        "unobserved_candidates": audit["candidate_count"] - len(assets),
        "summary": {
            "attribution_max_residual": audit["max_absolute_score_residual"],
            "baseline_max_residual": baseline["baseline_max_score_residual"],
            "shap_targets_passed": len(passed),
            "shap_targets_no_reference": len(assets) - len(passed),
            "shap_max_residual": max(
                (row["completeness_residual"] for row in passed), default=None
            ),
            "shap_max_order_delta": max(
                (row["reference_order_max_delta"] for row in passed), default=None
            ),
            "counterfactual_goals": len(goals),
            "counterfactual_found": states["found"],
            "counterfactual_unreachable": states["unreachable"],
            "counterfactual_already_satisfied": states["already_satisfied"],
            "counterfactual_unavailable": len(unavailable),
            "counterfactual_replay_passed": len(goals),
        },
        "shap": shap,
        "counterfactuals": goals,
        "unavailable_features": unavailable,
        "elapsed_seconds": perf_counter() - start,
    }
