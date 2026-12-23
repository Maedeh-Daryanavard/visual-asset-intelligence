"""Opt-in screening thresholds for observed performance and prediction drift."""

import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from visual_asset_intelligence.mlops.drift_baseline import FEATURES
from visual_asset_intelligence.mlops.evidence import canonical_digest
from visual_asset_intelligence.mlops.registry import StrictRecord

MAX_POLICY_BYTES = 16 * 1024
MAX_QUERY_EVENTS = 10_000
MinCount = Annotated[int, Field(ge=2, le=MAX_QUERY_EVENTS)]
Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Percent = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class AlertPolicy(StrictRecord):
    """Operator-chosen thresholds, not calibrated production SLOs."""

    schema_version: Literal[1] = 1
    min_operations: MinCount
    min_fresh_inferences: MinCount
    min_resource_samples: MinCount
    min_drift_samples: MinCount
    max_service_error_rate: Fraction | None
    max_inference_p95_ms: Positive | None
    max_host_ram_p95_percent: Percent | None
    max_drift_psi: Positive | None
    max_drift_jsd_bits: Fraction | None

    @model_validator(mode="after")
    def check_enabled(self):
        if all(
            getattr(self, name) is None
            for name in (
                "max_service_error_rate",
                "max_inference_p95_ms",
                "max_host_ram_p95_percent",
                "max_drift_psi",
                "max_drift_jsd_bits",
            )
        ):
            raise ValueError("At least one threshold must be configured.")
        return self

    @property
    def policy_sha256(self):
        return canonical_digest(self.model_dump(mode="json"))


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate policy key.")
        result[key] = value
    return result


def read_policy(path: Path) -> AlertPolicy:
    with path.open("rb") as stream:
        raw = stream.read(MAX_POLICY_BYTES + 1)
    if len(raw) > MAX_POLICY_BYTES:
        raise ValueError("Alert policy exceeds its size limit.")
    return AlertPolicy.model_validate(json.loads(raw, object_pairs_hook=_unique_pairs))


def evaluate_alerts(policy: AlertPolicy, performance: dict, drift: dict) -> dict:
    """Evaluate explicit upper bounds; missing samples are never a passing check."""
    checks = []

    def check(
        metric,
        threshold,
        minimum,
        count,
        value,
        *,
        scope,
        identity=None,
        feature=None,
        unavailable=None,
    ):
        if threshold is None:
            return
        if unavailable is not None:
            status = "not_evaluated"
            reason = unavailable
            value = None
        elif count < minimum:
            status = "not_evaluated"
            reason = "insufficient_samples"
            value = None
        elif value is None:
            status = "not_evaluated"
            reason = "metric_unavailable"
        elif not math.isfinite(value):
            raise ValueError("Non-finite alert metric.")
        else:
            status = "triggered" if value > threshold else "within_threshold"
            reason = None
        checks.append(
            {
                "scope": scope,
                "model_name": identity["model_name"] if identity else None,
                "model_version": identity["model_version"] if identity else None,
                "feature": feature,
                "metric": metric,
                "comparison": "greater_than",
                "threshold": threshold,
                "minimum_samples": minimum,
                "observed_count": count,
                "value": value,
                "status": status,
                "reason": reason,
            }
        )

    totals = performance["totals"]
    check(
        "service_error_rate",
        policy.max_service_error_rate,
        policy.min_operations,
        totals["operations"],
        totals["service_error_rate"],
        scope="observed_operations",
    )
    host_ram = totals["resources"]["host_ram_used_percent"]
    check(
        "host_ram_p95_percent",
        policy.max_host_ram_p95_percent,
        policy.min_resource_samples,
        host_ram["count"],
        host_ram["p95"],
        scope="observed_host_resource_samples",
    )
    groups = performance["by_model_version"]
    if not groups:
        check(
            "inference_p95_ms",
            policy.max_inference_p95_ms,
            policy.min_fresh_inferences,
            0,
            None,
            scope="model_version",
            unavailable="no_observed_model",
        )
    for item in groups:
        latency = item["metrics"]["inference_latency_ms"]
        check(
            "inference_p95_ms",
            policy.max_inference_p95_ms,
            policy.min_fresh_inferences,
            latency["count"],
            latency["p95"],
            scope="model_version",
            identity=item,
        )

    thresholds = (
        ("population_stability_index", policy.max_drift_psi),
        ("jensen_shannon_divergence_bits", policy.max_drift_jsd_bits),
    )
    if drift["report"] is None:
        for metric, threshold in thresholds:
            check(
                metric,
                threshold,
                policy.min_drift_samples,
                0,
                None,
                scope="prediction_drift",
                unavailable=drift["status"],
            )
    else:
        report = drift["report"]
        if report["window"] != performance["window"]:
            raise ValueError("Alert reports must use the same telemetry window.")
        for item in report["by_model_version"]:
            for name in (*FEATURES, "predicted_scenes"):
                values = (
                    item["predicted_scenes"]
                    if name == "predicted_scenes"
                    else (item["features"] or {}).get(name)
                )
                for metric, threshold in thresholds:
                    check(
                        metric,
                        threshold,
                        policy.min_drift_samples,
                        item["observed_count"],
                        values[metric] if values is not None else None,
                        scope="prediction_drift",
                        identity=item,
                        feature=name,
                        unavailable=(
                            "insufficient_reference_or_observed_samples"
                            if values is None
                            or item["reference_count"] < policy.min_drift_samples
                            else None
                        ),
                    )
        for item in report["unmatched_versions"]:
            for metric, threshold in thresholds:
                check(
                    metric,
                    threshold,
                    policy.min_drift_samples,
                    item["observed_count"],
                    None,
                    scope="prediction_drift",
                    identity=item,
                    unavailable="no_matching_reference",
                )

    counts = {
        status: sum(item["status"] == status for item in checks)
        for status in ("triggered", "within_threshold", "not_evaluated")
    }
    if counts["triggered"]:
        status = "triggered"
    elif not counts["within_threshold"]:
        status = "not_evaluated"
    elif counts["not_evaluated"]:
        status = "partially_evaluated"
    else:
        status = "within_thresholds"
    return {
        "schema_version": 1,
        "status": status,
        "policy_sha256": policy.policy_sha256,
        "window": performance["window"],
        "counts": counts,
        "checks": checks,
        "limitations": [
            "Screening of retained observations, not a production health guarantee.",
            "Thresholds are operator-selected, not calibrated statistical alarms.",
            "Prediction drift does not establish accuracy loss or concept drift.",
            "No notification, model switch or retraining is triggered.",
        ],
    }
