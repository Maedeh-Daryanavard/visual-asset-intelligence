"""Verify the opt-in monitoring HTTP contract with an isolated empty store."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from visual_asset_intelligence.mlops.alert_policy import read_policy
from visual_asset_intelligence.mlops.drift_baseline import read_baseline


def require(condition, label):
    if not condition:
        raise RuntimeError(f"Validation failed: {label}")


def call(base, route, **params):
    url = f"{base.rstrip('/')}/monitoring/{route}"
    if params:
        url += "?" + urlencode(params)
    try:
        with urlopen(url, timeout=30) as response:
            require(response.headers.get("Cache-Control") == "no-store", "cache header")
            return response.status, json.load(response)
    except HTTPError as exc:
        with exc:
            return exc.code, json.load(exc)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args):
    require(not args.directory.exists(), "isolated, nonexistent telemetry directory")
    baseline = read_baseline(args.baseline)
    policy = read_policy(args.policy)
    before = digest(args.baseline), digest(args.policy)
    status, config = call(args.base_url, "config")
    require(status == 200 and config["enabled"], "monitoring configured")
    require(config["drift_status"] == "configured", "baseline configuration")
    require(config["alert_policy_status"] == "configured", "policy configuration")
    require(config["alert_policy_sha256"] == policy.policy_sha256, "policy digest")
    require(config["drift_min_samples"] == policy.min_drift_samples, "minimum samples")
    print("PASS: monitoring configuration and policy provenance")

    for params in (
        {"limit": 0},
        {"limit": 10001},
        {"window_minutes": 1441},
        {"directory": "client-chosen"},
        {"baseline": "client-chosen"},
        {"policy": "client-chosen"},
    ):
        status, _ = call(args.base_url, "snapshot", **params)
        require(status == 422, "invalid or client-controlled options rejected")
    print("PASS: bounded requests and no client-controlled paths or policies")

    status, data = call(args.base_url, "snapshot", window_minutes=60, limit=1000)
    require(status == 200, "snapshot response")
    performance = data["performance"]
    drift = data["drift"]["report"]
    alerts = data["alerts"]
    require(performance["status"] == "no_observed_events", "empty performance")
    require(performance["totals"]["operations"] == 0, "zero observed operations")
    require(performance["totals"]["failure_rate"] is None, "unknown failure rate")
    require(drift is not None, "verified baseline used for drift report")
    require(
        drift["baseline_sha256"] == baseline.baseline_sha256,
        "baseline identity",
    )
    require(drift["status"] == "no_evaluable_model", "empty drift status")
    require(performance["window"] == drift["window"] == alerts["window"], "same window")
    require(alerts["status"] == "not_evaluated", "empty alerts")
    require(alerts["policy_sha256"] == policy.policy_sha256, "alert policy identity")
    require(
        alerts["counts"]["triggered"] == 0
        and alerts["counts"]["within_threshold"] == 0
        and alerts["counts"]["not_evaluated"] > 0,
        "no false pass or false trigger",
    )
    require(
        all(check["value"] is None for check in alerts["checks"]),
        "missing observations are explicit",
    )
    expected = {
        (ref.model_name, ref.model_version): ref.sample_count for ref in baseline.models
    }
    observed = {
        (item["model_name"], item["model_version"]): item["reference_count"]
        for item in drift["by_model_version"]
    }
    require(expected == observed, "both exact model references")
    require(
        all(
            item["observed_count"] == 0
            and item["status"] == "insufficient_samples"
            and item["features"] is None
            for item in drift["by_model_version"]
        ),
        "insufficient evidence preserved",
    )
    print("PASS: shared snapshot, both model references and missing-data semantics")

    for route, expected_status in (
        ("performance", "no_observed_events"),
        ("drift", "no_evaluable_model"),
        ("alerts", "not_evaluated"),
    ):
        status, body = call(args.base_url, route)
        require(status == 200 and body["status"] == expected_status, route)
    print("PASS: individual monitoring read endpoints")
    require(
        before == (digest(args.baseline), digest(args.policy)), "reference unchanged"
    )
    require(not args.directory.exists(), "no telemetry store created on read")
    print("PASS: reference and policy bytes unchanged; empty store not created")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "status": "passed",
                    "scope": "isolated_empty_store_http_contract",
                    "configuration": config,
                    "snapshot": data,
                },
                stream,
                indent=2,
                allow_nan=False,
            )
            stream.write("\n")
        print("Report:", args.output)
    print("MONITORING API EMPTY-STORE VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
