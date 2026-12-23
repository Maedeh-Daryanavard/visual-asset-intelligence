"""Audit a bounded, paired CPU inference workload against live telemetry."""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlsplit

from scripts.check_monitoring_api import call as monitoring_call
from scripts.check_monitoring_api import digest, require
from scripts.check_multi_model_serving import call as aesthetic_call
from scripts.check_multi_model_serving import load_config
from visual_asset_intelligence.datasets.aadb import ATTRIBUTES
from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.mlops.alert_policy import evaluate_alerts, read_policy
from visual_asset_intelligence.mlops.drift import drift_report
from visual_asset_intelligence.mlops.drift_baseline import read_baseline
from visual_asset_intelligence.mlops.evidence import canonical_digest
from visual_asset_intelligence.mlops.monitoring_metrics import performance_report
from visual_asset_intelligence.mlops.telemetry import (
    PredictionObservation,
    TelemetryStore,
)
from visual_asset_intelligence.schemas.aesthetics import AestheticPrediction

LIMIT = 1000
WINDOW_MINUTES = 60


def check_loopback(base):
    parsed = urlsplit(base)
    require(
        parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        and parsed.username is None
        and parsed.password is None
        and parsed.path in {"", "/"}
        and not parsed.query
        and not parsed.fragment,
        "workload may upload images only to the local HTTP API",
    )


def select_samples(manifest, count, seed):
    items = sorted(manifest["samples"], key=lambda item: item["asset_id"])
    require(type(count) is int and 1 <= count <= min(100, len(items)), "sample budget")
    require(len({item["asset_id"] for item in items}) == len(items), "unique assets")
    return random.Random(seed).sample(items, count)


def expected_observation(result):
    attributes = {item.name: item.score for item in result.attributes}
    require(len(result.attributes) == len(attributes), "unique attribute names")
    require(set(attributes) == set(ATTRIBUTES), "complete attribute inventory")
    return PredictionObservation(
        overall_score=result.overall_score,
        attributes=attributes,
        scene_label=result.scene.label,
        scene_index=result.scene.class_index,
        scene_confidence=result.scene.confidence,
    )


def verify_prediction_event(event, model, result):
    require(
        event.source == "upload"
        and event.outcome == "inferred"
        and event.requested_model == model
        and event.model_name == result.model_name
        and event.model_version == result.model_version,
        "fresh upload event bound to exact checkpoint",
    )
    require(event.prediction == expected_observation(result), "response/event parity")
    require(event.inference_ms == result.inference_time_ms, "inference timing parity")
    require(event.operation_ms >= event.inference_ms, "operation encloses inference")


def verify_events(events, predictions, policy):
    require(len(events) == len(predictions) + 1, "one event per observed operation")
    for event, (model, result) in zip(events[:-1], predictions, strict=True):
        verify_prediction_event(event, model, result)
    failure = events[-1]
    require(
        failure.outcome == "invalid_image"
        and failure.source == "upload"
        and failure.requested_model == "student"
        and failure.model_name is None
        and failure.model_version is None
        and failure.prediction is None
        and failure.inference_ms is None,
        "intentional invalid image has no attributed prediction or inference latency",
    )
    for model in ("teacher", "student"):
        sampled = sum(
            event.resources is not None
            for event in events[:-1]
            if event.requested_model == model
        )
        require(
            sampled >= policy.min_resource_samples,
            f"{model} resource observations meet policy minimum",
        )


def verify_snapshot(data, events, baseline, policy, count):
    performance = data["performance"]
    drift = data["drift"]["report"]
    alerts = data["alerts"]
    require(
        drift is not None
        and data["drift"]["status"] == "evaluated"
        and data["performance"]["status"] == "observed",
        "usable drift and performance reports",
    )
    window = performance["window"]
    require(
        window == drift["window"] == alerts["window"]
        and window["rows_in_window"] == len(events)
        and window["rows_read"] == len(events)
        and not window["read_limit_reached"],
        "entire controlled workload in common retained window",
    )
    kwargs = {
        "start": datetime.fromisoformat(window["start_utc"]),
        "end": datetime.fromisoformat(window["end_utc"]),
        "read_limit": window["read_limit"],
    }
    # Reuse the production aggregators independently on the client-side row read.
    replayed_performance = performance_report(events, **kwargs)
    replayed_drift = drift_report(
        baseline, events, min_samples=policy.min_drift_samples, **kwargs
    )
    replayed_alerts = evaluate_alerts(
        policy,
        replayed_performance,
        {"status": replayed_drift["status"], "report": replayed_drift},
    )
    require(performance == replayed_performance, "performance replay parity")
    require(drift == replayed_drift, "prediction drift replay parity")
    require(alerts == replayed_alerts, "alert policy replay parity")
    totals = performance["totals"]
    require(
        totals["fresh_inferences"] == 2 * count
        and totals["operations"] == 2 * count + 1
        and totals["failed_operations"] == 1
        and totals["outcomes"]["invalid_image"] == 1
        and totals["service_error_rate"] == 0.0
        and totals["cache_hits"] == 0,
        "controlled outcomes and failure accounting",
    )
    require(
        drift["baseline_sha256"] == baseline.baseline_sha256
        and drift["totals"]["matched_inferences"] == 2 * count
        and drift["totals"]["unmatched_inferences"] == 0
        and drift["totals"]["excluded_non_fresh_operations"] == 1,
        "version matched fresh predictions only",
    )
    require(
        all(
            item["status"] == "evaluated"
            and item["observed_count"] == count
            and item["reference_count"] == baseline.manifest_count
            and len(item["features"]) == 12
            and sum(item["predicted_scenes"]["observed_counts"]) == count
            for item in drift["by_model_version"]
        ),
        "each model has all numeric and categorical drift results",
    )
    require(
        data["process_counters"] == {"recorded": len(events), "dropped": 0},
        "no dropped or extraneous events since fresh process start",
    )


def run(args):
    check_loopback(args.base_url)
    require(not args.directory.exists(), "fresh nonexistent telemetry directory")
    require(not args.output.exists(), "report output does not already exist")
    baseline = read_baseline(args.baseline)
    policy = read_policy(args.policy)
    reference_files = digest(args.baseline), digest(args.policy)
    manifest = verify_manifest(args.manifest, Path.cwd())
    require(
        manifest["manifest_sha256"] == baseline.manifest_sha256
        and len(manifest["samples"]) == baseline.manifest_count,
        "workload uses the verified full reference manifest",
    )
    selected = select_samples(manifest, args.samples_per_model, args.selection_seed)
    count = len(selected)
    require(
        count
        >= max(
            policy.min_fresh_inferences,
            policy.min_drift_samples,
            policy.min_resource_samples,
        )
        and 2 * count + 1 >= policy.min_operations
        and baseline.manifest_count >= policy.min_drift_samples,
        "workload must meet the configured sample requirements",
    )
    status, config = monitoring_call(args.base_url, "config")
    require(
        status == 200
        and config["enabled"]
        and config["resource_collection_enabled"]
        and config["drift_status"] == "configured"
        and config["alert_policy_status"] == "configured"
        and config["alert_policy_sha256"] == policy.policy_sha256
        and config["retention_max_events"] >= 2 * count + 1
        and config["process_counters"] == {"recorded": 0, "dropped": 0},
        "fresh monitoring process, resources and policy",
    )
    status, empty = monitoring_call(
        args.base_url, "snapshot", window_minutes=WINDOW_MINUTES, limit=LIMIT
    )
    require(
        status == 200
        and empty["performance"]["status"] == "no_observed_events"
        and empty["drift"]["report"] is not None
        and empty["drift"]["report"]["baseline_sha256"] == baseline.baseline_sha256
        and empty["alerts"]["status"] == "not_evaluated"
        and not args.directory.exists(),
        "isolated empty API and exact reference",
    )
    catalog, models = load_config(args.base_url)
    require(
        all(row["configured"] and row["device"] == "cpu" for row in models.values())
        and not any(row["model_loaded"] for row in models.values())
        and catalog["max_resident_models"] == 1,
        "both CPU models configured, fresh single-resident serving process",
    )
    status, before_counts = aesthetic_call(args.base_url, "stats")
    require(status == 200, "aesthetic catalog counts before workload")
    store = TelemetryStore(args.directory / "events.sqlite3")
    refs = {model.model: model for model in baseline.models}
    predictions = []
    started = perf_counter()
    print(
        f"Paired workload: {count} unique images per model; seed={args.selection_seed}"
    )
    for model in ("teacher", "student"):
        ref = refs[model]
        for index, item in enumerate(selected, 1):
            path = Path(item["relative_path"])
            code, body = aesthetic_call(
                args.base_url, "predict", params={"model": model}, image=path
            )
            require(code == 200, f"{model} image {index}/{count}: HTTP {code}")
            result = AestheticPrediction.model_validate(body)
            require(
                result.asset_id is None
                and result.model_name == ref.model_name
                and result.model_version == ref.model_version,
                f"{model} exact checkpoint and nonregistering response",
            )
            predictions.append((model, result))
            if index == 1:
                require(store.path.is_file(), "server writes to intended local store")
                newest = store.recent(1)
                require(len(newest) == 1, "first event exists")
                verify_prediction_event(newest[0], model, result)
                _, current = load_config(args.base_url)
                require(
                    sum(row["model_loaded"] for row in current.values()) == 1
                    and current[model]["model_loaded"]
                    and current[model]["model_version"] == ref.model_version,
                    "correct single resident checkpoint",
                )
            if index == 1 or index % 8 == 0 or index == count:
                print(
                    f"PASS: {model} | {index}/{count}"
                    f" | inference={result.inference_time_ms:.1f} ms",
                    flush=True,
                )
    print("PASS: paired fresh predictions and correct single-resident checkpoints")

    # Two prevalidation rejections must not enter telemetry, whereas a malformed
    # supported image reaches the measured prediction boundary and is observed.
    code, _ = aesthetic_call(
        args.base_url,
        "predict",
        params={"model": "invalid"},
        image=Path(selected[0]["relative_path"]),
    )
    require(code == 422, "unknown model rejected before observation")
    with TemporaryDirectory() as temporary:
        invalid_format = Path(temporary) / "probe.txt"
        invalid_format.write_bytes(b"not an image")
        code, _ = aesthetic_call(
            args.base_url, "predict", params={"model": "student"}, image=invalid_format
        )
        require(code == 400, "unsupported extension rejected before observation")
        require(len(store.recent(LIMIT)) == 2 * count, "prevalidation excluded")
        corrupt = Path(temporary) / "probe.jpg"
        corrupt.write_bytes(b"not an image")
        code, _ = aesthetic_call(
            args.base_url, "predict", params={"model": "student"}, image=corrupt
        )
        require(code == 400, "corrupt image rejected inside monitored boundary")
    elapsed = perf_counter() - started
    events = store.recent(LIMIT)
    verify_events(events, predictions, policy)
    print("PASS: response/event parity, resource sampling and rejection boundaries")

    # No further prediction requests after the controlled sequence.
    status, after_counts = aesthetic_call(args.base_url, "stats")
    require(status == 200 and after_counts == before_counts, "catalog counts unchanged")
    before_store = digest(store.path)
    status, data = monitoring_call(
        args.base_url, "snapshot", window_minutes=WINDOW_MINUTES, limit=LIMIT
    )
    require(status == 200, "monitoring workload snapshot")
    verify_snapshot(data, events, baseline, policy, count)
    require(digest(store.path) == before_store, "snapshot does not change telemetry")
    require(
        reference_files == (digest(args.baseline), digest(args.policy)),
        "reference and policy bytes unchanged",
    )
    print("PASS: performance, drift and alert summaries replayed from retained events")
    print("PASS: catalog, telemetry, reference and policy unchanged by reads")

    report = {
        "schema_version": 1,
        "status": "passed",
        "scope": "controlled_paired_cpu_workload_not_production_drift",
        "manifest_sha256": baseline.manifest_sha256,
        "baseline_sha256": baseline.baseline_sha256,
        "comparison_sha256": baseline.comparison_sha256,
        "selection_seed": args.selection_seed,
        "selection_sha256": canonical_digest(
            {"asset_ids": [item["asset_id"] for item in selected]}
        ),
        "samples_per_model": count,
        "fresh_inferences": 2 * count,
        "prevalidation_rejections": 2,
        "observed_invalid_images": 1,
        "elapsed_seconds": elapsed,
        "catalog_counts_unchanged": True,
        "telemetry_sha256": before_store,
        "snapshot": data,
        "limitations": [
            "The same selected reference images are used for both models.",
            "Cold loads enter operation latency, not reported inference latency.",
            "Process resources include shared runtime overhead.",
            "No independent production distribution or accuracy labels are evaluated.",
            "Alert triggers are not a failure of this validation.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for item in data["performance"]["by_model_version"]:
        metrics = item["metrics"]
        latency = metrics["inference_latency_ms"]
        print(
            f"{item['model_name']}: n={latency['count']}; "
            f"mean={latency['mean']:.2f} ms; p95={latency['p95']:.2f} ms"
        )
    print("Alert status:", data["alerts"]["status"])
    print("Alert counts:", data["alerts"]["counts"])
    print("Report:", args.output)
    print("REAL MONITORING WORKLOAD VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--samples-per-model", type=int, default=36)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
