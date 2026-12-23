"""Replay a retained workload and publish aggregate monitoring evidence offline."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.check_monitoring_api import digest, require
from scripts.check_monitoring_workload import LIMIT, select_samples, verify_snapshot
from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.mlops.alert_policy import read_policy
from visual_asset_intelligence.mlops.drift_baseline import read_baseline
from visual_asset_intelligence.mlops.evidence import canonical_digest
from visual_asset_intelligence.mlops.telemetry import TelemetryStore

MAX_REPORT_BYTES = 16 * 1024 * 1024
MODELS = ("teacher", "student")
COLORS = ("#46658b", "#07877f")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate workload report key.")
        result[key] = value
    return result


def read_report(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    require(len(raw) <= MAX_REPORT_BYTES, "bounded workload report")
    report = json.loads(raw, object_pairs_hook=_unique_pairs)
    require(isinstance(report, dict), "workload report object")
    canonical_digest(report)  # Reject non-finite numbers, including unused fields.
    return report


def replay(args):
    inputs = (args.workload, args.baseline, args.policy)
    store = TelemetryStore(args.directory / "events.sqlite3")
    paths = (*inputs, store.path)
    before = tuple(digest(path) for path in paths)
    report = read_report(args.workload)
    baseline = read_baseline(args.baseline)
    policy = read_policy(args.policy)
    manifest = verify_manifest(args.manifest, Path.cwd())
    require(
        report["schema_version"] == 1
        and report["status"] == "passed"
        and report["scope"] == "controlled_paired_cpu_workload_not_production_drift"
        and report["catalog_counts_unchanged"] is True,
        "successful workload contract",
    )
    require(
        report["manifest_sha256"]
        == baseline.manifest_sha256
        == manifest["manifest_sha256"]
        and len(manifest["samples"]) == baseline.manifest_count
        and report["baseline_sha256"] == baseline.baseline_sha256
        and report["comparison_sha256"] == baseline.comparison_sha256,
        "reference provenance",
    )
    require(report["telemetry_sha256"] == before[-1], "unaltered telemetry file")
    count = report["samples_per_model"]
    seed = report["selection_seed"]
    require(type(seed) is int, "selection seed")
    selected = select_samples(manifest, count, seed)
    require(
        canonical_digest({"asset_ids": [item["asset_id"] for item in selected]})
        == report["selection_sha256"],
        "deterministic selection digest",
    )
    require(
        report["fresh_inferences"] == 2 * count
        and report["prevalidation_rejections"] == 2
        and report["observed_invalid_images"] == 1
        and math.isfinite(report["elapsed_seconds"])
        and report["elapsed_seconds"] > 0,
        "workload accounting",
    )
    events = store.recent(LIMIT)
    require(len(events) == 2 * count + 1, "complete isolated retained workload")
    for model, start in (("teacher", 0), ("student", count)):
        block = events[start : start + count]
        ref = next(item for item in baseline.models if item.model == model)
        require(
            all(
                event.source == "upload"
                and event.outcome == "inferred"
                and event.requested_model == model
                and event.model_name == ref.model_name
                and event.model_version == ref.model_version
                and event.operation_ms >= event.inference_ms
                for event in block
            ),
            "paired event ordering, exact checkpoint and timing",
        )
        require(
            sum(event.resources is not None for event in block)
            >= policy.min_resource_samples,
            "per-model resource evidence",
        )
    failure = events[-1]
    require(
        failure.outcome == "invalid_image"
        and failure.source == "upload"
        and failure.requested_model == "student"
        and failure.model_version is None,
        "observed invalid-image boundary",
    )
    verify_snapshot(report["snapshot"], events, baseline, policy, count)
    require(
        before == tuple(digest(path) for path in paths),
        "all source evidence unchanged during replay",
    )
    return report, before[0]


def model_metrics(report):
    records = report["snapshot"]["performance"]["by_model_version"]
    drift = report["snapshot"]["drift"]["report"]["by_model_version"]
    metrics_by_name = {
        (item["model_name"], item["model_version"]): item["metrics"] for item in records
    }
    return {
        item["model"]: (
            metrics_by_name[(item["model_name"], item["model_version"])],
            item,
        )
        for item in drift
    }


def fmt(value, digits=2):
    return "N/A" if value is None else f"{value:.{digits}f}"


def render_summary(report, workload_sha):
    snapshot = report["snapshot"]
    performance = snapshot["performance"]
    counts = performance["totals"]
    alerts = snapshot["alerts"]
    models = model_metrics(report)
    count = report["samples_per_model"]
    reference_count = models["teacher"][1]["reference_count"]
    teacher_mean = models["teacher"][0]["inference_latency_ms"]["mean"]
    student_mean = models["student"][0]["inference_latency_ms"]["mean"]
    speedup = teacher_mean / student_mean if student_mean > 0 else None
    reduction = 100 * (1 - student_mean / teacher_mean) if teacher_mean > 0 else None
    lines = [
        "# Live Model Monitoring — Controlled CPU Workload",
        "",
        "Phase 5 — Issue #104. Offline replay of successful Step 85.F validation.",
        "The original retained SQLite rows, baseline and policy were rechecked",
        "against the saved shared snapshot; no model inference was performed.",
        "",
        "## Protocol and outcomes",
        "",
        f"- {count} distinct reference images per model; "
        f"seed {report['selection_seed']}.",
        "- Same image selection; Teacher then Student; single resident model.",
        f"- {reference_count} reference predictions per checkpoint.",
        f"- {counts['operations']} retained operations; "
        f"{counts['fresh_inferences']} fresh predictions; "
        f"{counts['outcomes']['invalid_image']} intentional observed invalid image.",
        f"- {report['prevalidation_rejections']} prevalidation rejections excluded.",
        f"- {counts['cache_hits']} cache hits; "
        f"{snapshot['process_counters']['dropped']} dropped events.",
        f"- Observed service error rate: {100 * counts['service_error_rate']:.2f}%.",
        "- Original workload reported unchanged catalog counts and "
        "response/event parity.",
        "- Offline replay confirmed performance, drift and alert snapshot parity.",
        "",
        "## Inference latency and resource observations",
        "",
        "| Metric | Teacher | Hybrid ANN–SNN Student |",
        "| --- | ---: | ---: |",
    ]

    def table_row(label, extract, digits=2):
        a, b = (extract(models[model][0]) for model in MODELS)
        lines.append(f"| {label} | {fmt(a, digits)} | {fmt(b, digits)} |")

    for label, key in (
        ("Mean inference (ms)", "mean"),
        ("P50 inference (ms)", "p50"),
        ("P95 inference (ms)", "p95"),
        ("P99 inference (ms)", "p99"),
    ):
        table_row(label, lambda m, k=key: m["inference_latency_ms"][k])
    table_row(
        "Fresh resource samples",
        lambda m: m["fresh_inference_resources"]["sampled_operations"],
        0,
    )
    for label, key, statistic in (
        ("Mean process CPU (%)", "process_cpu_percent", "mean"),
        ("Mean post-operation RSS (MiB)", "process_rss_after_mib", "mean"),
        ("P95 host RAM used (%)", "host_ram_used_percent", "p95"),
    ):
        table_row(
            label,
            lambda m, k=key, s=statistic: m["fresh_inference_resources"][k][s],
        )
    lines += [
        "",
        f"Mean inference speedup: **{fmt(speedup)}×**, "
        f"latency reduction: **{fmt(reduction)}%**.",
        "",
        "![Observed CPU inference latency](latency.png)",
        "",
        "Process-level RSS and CPU are not exclusive model allocations or peak memory.",
        "These timings are API-observed inference durations, not HTTP end-to-end",
        "latency or a saturation benchmark. Model loading can contribute to",
        "operation latency but is not timed separately; sequential order may",
        "influence resource readings.",
        "",
        "## Prediction distribution drift",
        "",
        "| Output | Model | KS | PSI | JSD (bits) | Wasserstein (native units) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for model in MODELS:
        drift = models[model][1]
        for feature, metrics in drift["features"].items():
            lines.append(
                f"| {feature} | {model} | {fmt(metrics['ks_statistic'], 4)} "
                f"| {fmt(metrics['population_stability_index'], 4)} "
                f"| {fmt(metrics['jensen_shannon_divergence_bits'], 4)} "
                f"| {fmt(metrics['wasserstein_native_units'], 4)} |"
            )
        scenes = drift["predicted_scenes"]
        lines.append(
            f"| Predicted scenes | {model} | N/A "
            f"| {fmt(scenes['population_stability_index'], 4)} "
            f"| {fmt(scenes['jensen_shannon_divergence_bits'], 4)} | N/A |"
        )
    lines += [
        "",
        "![Observed prediction distribution comparison](drift.png)",
        "",
        "## Alert policy screening",
        "",
        f"Overall status: **{alerts['status']}**.",
        "",
        "| Triggered | Within threshold | Not evaluated |",
        "| ---: | ---: | ---: |",
        f"| {alerts['counts']['triggered']} | "
        f"{alerts['counts']['within_threshold']} | "
        f"{alerts['counts']['not_evaluated']} |",
        "",
        "| Model | Feature | Metric | Observed value | Threshold |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for check in alerts["checks"]:
        if check["status"] == "triggered":
            lines.append(
                f"| {check['model_name'] or 'Global'} | {check['feature'] or 'N/A'} "
                f"| {check['metric']} | {fmt(check['value'], 4)} "
                f"| {fmt(check['threshold'], 4)} |"
            )
    if not alerts["counts"]["triggered"]:
        lines.append("| None | N/A | N/A | N/A | N/A |")
    lines += [
        "",
        "The thresholds are demonstration settings, not calibrated production SLOs.",
        "Alert triggers are not integration-test failures and do not "
        "initiate retraining.",
        "The selected images come from the reference population itself; finite-sample",
        "differences can trigger distribution metrics. These results establish neither",
        "production drift nor model accuracy degradation. No independent live labels,",
        "complete traffic coverage or full pipeline equivalence have been established.",
        "",
        "## Evidence provenance",
        "",
        "| Identifier | SHA256 / version |",
        "| --- | --- |",
        f"| Manifest | `{report['manifest_sha256']}` |",
        f"| Comparison | `{report['comparison_sha256']}` |",
        f"| Baseline | `{report['baseline_sha256']}` |",
        f"| Policy | `{alerts['policy_sha256']}` |",
        f"| Image selection | `{report['selection_sha256']}` |",
        f"| Workload JSON bytes | `{workload_sha}` |",
        f"| Telemetry SQLite bytes | `{report['telemetry_sha256']}` |",
    ]
    for model in MODELS:
        drift = models[model][1]
        lines.append(f"| {model} checkpoint | `{drift['model_version']}` |")
    lines += [
        "",
        "The digests support reproducibility and accidental-integrity checks,",
        "not authenticity. Original raw observations and workload artifacts remain",
        "in ignored local outputs. The published report contains only aggregates.",
        "",
    ]
    return "\n".join(lines)


def render_figures(report, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = model_metrics(report)
    labels = ["Teacher", "Student"]
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for index, key in enumerate(("mean", "p50", "p95", "p99")):
        values = [models[m][0]["inference_latency_ms"][key] for m in MODELS]
        for i, value in enumerate(values):
            bars = axis.bar(
                index + (i - 0.5) * 0.32,
                value,
                0.30,
                color=COLORS[i],
                label=labels[i] if index == 0 else None,
            )
            axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    axis.set_xticks(range(4), ["Mean", "P50", "P95", "P99"])
    axis.set_ylabel("Inference duration (ms)")
    axis.set_title("Paired CPU inference observations")
    axis.set_ylim(bottom=0, top=axis.get_ylim()[1] * 1.12)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "latency.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for axis, key, title in (
        (axes[0], "population_stability_index", "Overall score PSI"),
        (axes[1], "jensen_shannon_divergence_bits", "Overall score JSD (bits)"),
    ):
        values = [models[m][1]["features"]["overall_score"][key] for m in MODELS]
        bars = axis.bar(labels, values, color=COLORS, width=0.55)
        axis.bar_label(bars, fmt="%.3f", padding=3)
        axis.set_ylim(bottom=0, top=max(0.01, max(values)) * 1.25)
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Reference-subset distribution comparison (descriptive)")
    fig.savefig(directory / "drift.png", dpi=160)
    plt.close(fig)


def run(args):
    report, workload_sha = replay(args)
    print("Workload SHA256:", workload_sha)
    print("Baseline SHA256:", report["baseline_sha256"])
    print("MONITORING EVIDENCE REPLAY PASSED (NO MODEL LOADING)")
    if args.verify_only:
        return
    target = args.output_dir
    require(target is not None and not target.exists(), "new report directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        (staging / "report.md").write_text(
            render_summary(report, workload_sha), encoding="utf-8"
        )
        render_figures(report, staging)
        staging.rename(target)
    print("Report:", target / "report.md")
    print("MONITORING REPORT GENERATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only and args.output_dir is None:
        parser.error("--output-dir is required unless --verify-only is set")
    run(args)


if __name__ == "__main__":
    main()
