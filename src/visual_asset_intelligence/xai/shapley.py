"""Exact empirical interventional Shapley values for a fixed ranking policy."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.xai.ranking import TOLERANCE, audit_response

MAX_FEATURES = 11
MAX_REFERENCES = 20
METHOD = "exact_empirical_interventional_shap_v1"


@dataclass(frozen=True)
class ShapleyResult:
    baseline: float
    prediction: float
    values: tuple[float, ...]
    residual: float
    coalition_count: int


def exact_shap(
    target: Sequence[float],
    references: Sequence[Sequence[float]],
    predict: Callable[[tuple[float, ...]], float],
) -> ShapleyResult:
    """Enumerate coalitions under the uniform empirical reference distribution.

    v(S) = mean(f(target_S, reference_not_S)).
    The prediction function must be deterministic and accept hybrid rows.
    """
    n = len(target)
    if not 1 <= n <= MAX_FEATURES or not 1 <= len(references) <= MAX_REFERENCES:
        raise ValueError("Invalid feature or reference count.")
    if any(len(row) != n for row in references):
        raise ValueError("Reference feature dimensions differ from target.")
    if not all(math.isfinite(value) for row in (target, *references) for value in row):
        raise ValueError("All active features must be finite.")

    def evaluate(row):
        score = float(predict(row))
        if not math.isfinite(score):
            raise ValueError("Non-finite model score.")
        return score

    full = (1 << n) - 1
    coalition = []
    for mask in range(full + 1):
        if mask == full:
            coalition.append(evaluate(tuple(target)))
        else:
            coalition.append(
                math.fsum(
                    evaluate(
                        tuple(
                            target[j] if mask & (1 << j) else ref[j] for j in range(n)
                        )
                    )
                    for ref in references
                )
                / len(references)
            )
    phi = tuple(
        math.fsum(
            (coalition[mask | (1 << j)] - coalition[mask])
            / (n * math.comb(n - 1, mask.bit_count()))
            for mask in range(full)
            if not mask & (1 << j)
        )
        for j in range(n)
    )
    residual = coalition[full] - coalition[0] - math.fsum(phi)
    _check_close(residual, 0.0, "Shapley completeness")
    return ShapleyResult(coalition[0], coalition[full], phi, residual, full + 1)


def _check_close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=TOLERANCE):
        raise ValueError(f"{label} failed.")


def _require_comparable(target, reference):
    """Refuse comparisons that implicitly change missing-data policy or profile."""
    for left, right in zip(target["criteria"], reference["criteria"], strict=True):
        if (
            left["available"] != right["available"]
            or left["active"] != right["active"]
            or abs(left["effective_weight"] - right["effective_weight"]) > TOLERANCE
        ):
            raise ValueError(
                f"Reference rank {reference['rank']} has incompatible criterion "
                f"availability or weights ({left['name']}). "
                "Select reference ranks with the same realized policy."
            )
    left_attrs = {row["attribute_name"]: row for row in target["attributes"]}
    right_attrs = {row["attribute_name"]: row for row in reference["attributes"]}
    if left_attrs.keys() != right_attrs.keys():
        raise ValueError("Reference preference sets differ.")
    for name, left in left_attrs.items():
        right = right_attrs[name]
        if (
            left["available"] != right["available"]
            or abs(
                left["effective_attribute_weight"] - right["effective_attribute_weight"]
            )
            > TOLERANCE
        ):
            raise ValueError(
                f"Reference rank {reference['rank']} has incompatible "
                f"preference coverage ({name})."
            )


def _mean(values):
    return math.fsum(values) / len(values)


def _explain_features(
    rows, references, *, name_key, feature_key, weight_key, transform, observed_key
):
    """Explain a separable function using enumeration and a closed-form audit."""
    names = [row[name_key] for row in rows]
    active = [row for row in rows if row[weight_key] > 0]
    active_names = [row[name_key] for row in active]
    weights = [row[weight_key] for row in active]
    ref_maps = [{row[name_key]: row for row in ref} for ref in references]
    target_values = tuple(row[feature_key] for row in active)
    ref_values = [
        tuple(ref[name][feature_key] for name in active_names) for ref in ref_maps
    ]

    def predict(values):
        return math.fsum(
            weight * transform(row, value)
            for weight, row, value in zip(weights, active, values, strict=True)
        )

    if active:
        exact = exact_shap(target_values, ref_values, predict)
        shap_values = dict(zip(active_names, exact.values, strict=True))
    else:
        exact = ShapleyResult(0.0, 0.0, (), 0.0, 1)
        shap_values = {}

    # Independent check against the observed contribution data, including
    # every reference, not just the reconstructed target.
    _check_close(
        exact.prediction, math.fsum(row[observed_key] for row in rows), "Target score"
    )
    _check_close(
        exact.baseline,
        _mean([math.fsum(row[observed_key] for row in ref) for ref in references]),
        "Empirical baseline",
    )
    for values, ref in zip(ref_values, references, strict=True):
        _check_close(
            predict(values), math.fsum(r[observed_key] for r in ref), "Reference score"
        )

    explain_rows = []
    for name, row in zip(names, rows, strict=True):
        values = [ref[name][feature_key] for ref in ref_maps]
        value = row[feature_key]
        mean_feature = _mean(values) if all(v is not None for v in values) else None
        observed_mean = _mean([ref[name][observed_key] for ref in ref_maps])
        closed_form = row[observed_key] - observed_mean
        phi = shap_values.get(name, 0.0)
        _check_close(phi, closed_form, f"Closed-form audit: {name}")
        explain_rows.append(
            {
                "feature": name,
                "active": row[weight_key] > 0,
                "available": row["available"],
                "target_value": value,
                "reference_mean_value": mean_feature,
                "effective_weight": row[weight_key],
                "target_contribution": row[observed_key],
                "mean_reference_contribution": observed_mean,
                "shap_value": phi,
                "closed_form_value": closed_form,
            }
        )
    return exact, explain_rows


def explain_shap(
    response: RecommendationResponse,
    *,
    target_rank: int,
    reference_ranks: Sequence[int],
) -> dict:
    """Explain score differences relative to explicitly selected returned assets."""
    audit = audit_response(response)
    assets = audit["assets"]
    if not 1 <= len(reference_ranks) <= MAX_REFERENCES:
        raise ValueError("Choose between 1 and 20 reference ranks.")
    ranks = (target_rank, *reference_ranks)
    if any(type(rank) is not int or not 1 <= rank <= len(assets) for rank in ranks):
        raise ValueError("All ranks must be valid returned recommendation ranks.")
    if len(set(ranks)) != len(ranks):
        raise ValueError("Target and reference ranks must all be distinct.")
    target = assets[target_rank - 1]
    references = [assets[rank - 1] for rank in sorted(reference_ranks)]
    for reference in references:
        _require_comparable(target, reference)
    result, criteria = _explain_features(
        target["criteria"],
        [ref["criteria"] for ref in references],
        name_key="name",
        feature_key="score",
        weight_key="effective_weight",
        transform=lambda row, value: value,
        observed_key="contribution",
    )
    recorded_baseline = _mean([ref["score"] for ref in references])
    _check_close(result.baseline, recorded_baseline, "Observed baseline")
    _check_close(result.prediction, target["score"], "Observed target")
    residual = target["score"] - recorded_baseline - math.fsum(result.values)
    _check_close(residual, 0.0, "Observed score completeness")

    preference = None
    if target["attributes"]:
        nested, attrs = _explain_features(
            target["attributes"],
            [ref["attributes"] for ref in references],
            name_key="attribute_name",
            feature_key="normalized_score",
            weight_key="effective_attribute_weight",
            transform=lambda row, value: 1.0 - abs(value - row["target"]),
            observed_key="ranking_contribution",
        )
        for attr, row in zip(attrs, target["attributes"], strict=True):
            attr["preference_target"] = row["target"]
            attr["importance"] = row["importance"]
        parent_phi = next(
            row["shap_value"] for row in criteria if row["feature"] == "preference"
        )
        nested_residual = parent_phi - math.fsum(nested.values)
        _check_close(nested_residual, 0.0, "Nested preference completeness")
        preference = {
            "baseline_contribution": nested.baseline,
            "target_contribution": nested.prediction,
            "parent_shap_value": parent_phi,
            "sum_attribute_shap_values": math.fsum(nested.values),
            "residual": nested_residual,
            "coalition_count": nested.coalition_count,
            "attributes": attrs,
        }

    return {
        "schema_version": 1,
        "method": METHOD,
        "status": "passed",
        "scope": "fixed_policy_returned_candidates_same_response",
        "reference_distribution": "uniform_empirical",
        "absolute_tolerance": TOLERANCE,
        "provenance": audit["provenance"],
        "audited_results": audit["audited_results"],
        "target": {
            "rank": target_rank,
            "asset_id": target["asset_id"],
            "filename": target["filename"],
            "score": target["score"],
        },
        "references": [
            {key: ref[key] for key in ("rank", "asset_id", "filename", "score")}
            for ref in references
        ],
        "baseline_score": recorded_baseline,
        "score_delta": target["score"] - recorded_baseline,
        "sum_shap_values": math.fsum(result.values),
        "reconstructed_score": recorded_baseline + math.fsum(result.values),
        "residual": residual,
        "coalition_count": result.coalition_count,
        "criteria": criteria,
        "preference": preference,
    }
