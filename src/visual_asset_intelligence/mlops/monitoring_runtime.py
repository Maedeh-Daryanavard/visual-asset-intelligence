"""Bounded, server-configured read-only monitoring snapshots."""

import logging
import os
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from pathlib import Path

from visual_asset_intelligence.mlops.alert_policy import (
    MAX_QUERY_EVENTS,
    evaluate_alerts,
    read_policy,
)
from visual_asset_intelligence.mlops.drift import DEFAULT_MIN_SAMPLES, drift_report
from visual_asset_intelligence.mlops.drift_baseline import read_baseline
from visual_asset_intelligence.mlops.monitoring import (
    MonitoringSettings,
    process_counters,
)
from visual_asset_intelligence.mlops.monitoring_metrics import performance_report

logger = logging.getLogger(__name__)
DEFAULT_BASELINE_PATH = Path("outputs/evaluation/mlops/monitoring/drift_baseline.json")
DEFAULT_QUERY_LIMIT = 1000


def _baseline_path():
    value = os.getenv("VAI_MONITORING_BASELINE", str(DEFAULT_BASELINE_PATH))
    if not value.strip():
        raise ValueError("Invalid drift baseline configuration.")
    return Path(value)


def _policy_state():
    value = os.getenv("VAI_MONITORING_POLICY")
    if value is None:
        return "not_configured", None
    try:
        if not value.strip():
            raise ValueError("Empty policy configuration.")
        return "configured", read_policy(Path(value))
    except (OSError, ValueError):
        logger.warning("Monitoring alert policy is unavailable.")
        return "invalid_policy", None


def _drift_status():
    try:
        if not _baseline_path().is_file():
            return "baseline_missing"
        if find_spec("scipy") is None or find_spec("numpy") is None:
            return "dependency_unavailable"
        return "configured"
    except (OSError, ValueError):
        return "baseline_unavailable"


def configuration(settings: MonitoringSettings) -> dict:
    policy_state, policy = _policy_state() if settings.enabled else ("disabled", None)
    return {
        "schema_version": 1,
        "enabled": settings.enabled,
        "resource_collection_enabled": settings.collect_resources,
        "retention_max_events": settings.max_events,
        "max_query_events": MAX_QUERY_EVENTS,
        "default_query_limit": DEFAULT_QUERY_LIMIT,
        "max_window_minutes": 1440,
        "default_window_minutes": 60,
        "drift_status": _drift_status() if settings.enabled else "disabled",
        "drift_min_samples": (
            policy.min_drift_samples if policy else DEFAULT_MIN_SAMPLES
        ),
        "alert_policy_status": policy_state,
        "alert_policy": policy.model_dump(mode="json") if policy else None,
        "alert_policy_sha256": policy.policy_sha256 if policy else None,
        "process_counters": process_counters(),
        "counter_scope": "current_api_process_since_start",
        "coverage": "retained_observed_operations_only",
    }


def _drift(events, start, end, limit, minimum):
    status = _drift_status()
    if status != "configured":
        return {"status": status, "report": None}
    try:
        baseline = read_baseline(_baseline_path())
    except (OSError, ValueError):
        logger.warning("Monitoring drift baseline failed validation.")
        return {"status": "invalid_baseline", "report": None}
    try:
        report = drift_report(
            baseline,
            events,
            start=start,
            end=end,
            read_limit=limit,
            min_samples=minimum,
        )
    except ImportError:
        return {"status": "dependency_unavailable", "report": None}
    except (ArithmeticError, ValueError):
        logger.warning("Monitoring drift statistics are unavailable.")
        return {"status": "statistics_unavailable", "report": None}
    return {"status": report["status"], "report": report}


def snapshot(
    settings: MonitoringSettings,
    *,
    window_minutes: int,
    limit: int,
    include_drift: bool = True,
    include_alerts: bool = True,
    end: datetime | None = None,
) -> dict:
    """Use one committed row read and identical UTC bounds for every section."""
    if not settings.enabled:
        raise ValueError("Monitoring is disabled.")
    if type(window_minutes) is not int or not 1 <= window_minutes <= 1440:
        raise ValueError("Invalid monitoring window.")
    if type(limit) is not int or not 1 <= limit <= MAX_QUERY_EVENTS:
        raise ValueError("Invalid monitoring query limit.")
    events = settings.store().recent(limit)
    end = end or datetime.now(timezone.utc)
    start = end - timedelta(minutes=window_minutes)
    performance = performance_report(events, start=start, end=end, read_limit=limit)
    policy_state, policy = (
        _policy_state() if include_drift or include_alerts else ("not_requested", None)
    )
    if include_drift or include_alerts:
        drift = _drift(
            events,
            start,
            end,
            limit,
            policy.min_drift_samples if policy else DEFAULT_MIN_SAMPLES,
        )
    else:
        drift = {"status": "not_requested", "report": None}
    alerts = None
    if include_alerts:
        if policy is None:
            alerts = {
                "schema_version": 1,
                "status": policy_state,
                "policy_sha256": None,
                "window": performance["window"],
                "counts": None,
                "checks": [],
            }
        else:
            alerts = evaluate_alerts(policy, performance, drift)
    return {
        "schema_version": 1,
        "performance": performance,
        "drift": drift,
        "alerts": alerts,
        "process_counters": process_counters(),
        "counter_scope": "current_api_process_since_start",
    }
