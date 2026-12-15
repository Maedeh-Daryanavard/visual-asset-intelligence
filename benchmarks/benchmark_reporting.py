"""Performance aggregation and JSON reporting."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RESOURCE_COUNT_FIELDS = (
    "total_assets",
    "dinov2_vectors",
    "clip_vectors",
    "aesthetic_predictions",
    "predicted_assets",
    "attribute_predictions",
    "aesthetic_coverage_percent",
)


def compare_resource_counts(
    before: dict,
    after: dict,
) -> dict:
    """Compare resource counts before and after benchmarking."""

    differences = {}

    for field in RESOURCE_COUNT_FIELDS:
        if before[field] != after[field]:
            differences[field] = {
                "before": before[field],
                "after": after[field],
            }

    return {
        "resource_counts_unchanged": not differences,
        "differences": differences,
    }


def enrich_resource_metrics(result: dict) -> None:
    """Calculate CPU cost per measured request."""

    resources = result.get("resource_usage")

    if resources is None:
        return

    cpu_time = resources.get("process_cpu_time_seconds")
    measured = result["measured_requests"]

    if cpu_time is not None and measured > 0:
        resources["cpu_time_per_request_ms"] = cpu_time * 1000 / measured
    else:
        resources["cpu_time_per_request_ms"] = None


def calculate_scaling_metrics(
    results: list[dict],
) -> list[dict]:
    """Compare concurrent throughput with one-client throughput."""

    baselines = {
        result["scenario"]: result
        for result in results
        if result["mode"] == "concurrent"
        and result["concurrent_clients"] == 1
        and result["failed_requests"] == 0
    }

    scaling = []

    for result in results:
        if result["mode"] != "concurrent":
            continue

        baseline = baselines.get(result["scenario"])

        clients = result["concurrent_clients"]

        speedup = None
        efficiency = None
        latency_multiplier = None
        ranking_consistent = None

        if baseline is not None and result["failed_requests"] == 0:
            baseline_throughput = baseline["successful_requests_per_second"]

            if baseline_throughput > 0:
                speedup = result["successful_requests_per_second"] / baseline_throughput

                efficiency = 100 * speedup / clients

            baseline_latency = baseline["statistics"].get("http_latency_ms")

            current_latency = result["statistics"].get("http_latency_ms")

            if baseline_latency and current_latency:
                if baseline_latency["mean"] > 0:
                    latency_multiplier = (
                        current_latency["mean"] / baseline_latency["mean"]
                    )

            reference = baseline.get("reference_ranking")
            current = result.get("reference_ranking")

            if reference is not None and current is not None:
                ranking_consistent = reference == current

        scaling.append(
            {
                "scenario": result["scenario"],
                "concurrent_clients": clients,
                "successful_requests_per_second": result[
                    "successful_requests_per_second"
                ],
                "baseline_available": baseline is not None,
                "throughput_speedup": speedup,
                "scaling_efficiency_percent": efficiency,
                "mean_latency_multiplier": latency_multiplier,
                "reference_ranking_consistent": ranking_consistent,
            }
        )

    return scaling


def summarize_results(
    results: list[dict],
) -> dict:
    """Aggregate request counts and benchmark outcomes."""

    measured = sum(item["measured_requests"] for item in results)

    successful = sum(item["successful_requests"] for item in results)

    failed = sum(item["failed_requests"] for item in results)

    warmup = sum(item["warmup_requests"] for item in results)

    return {
        "configuration_count": len(results),
        "total_measured_requests": measured,
        "total_warmup_requests": warmup,
        "total_successful_requests": successful,
        "total_failed_requests": failed,
        "success_rate": successful / measured if measured else 0,
        "error_rate": failed / measured if measured else 0,
        "all_requests_successful": (measured > 0 and failed == 0),
    }


def build_report(
    preflight: dict,
    configuration: dict,
    results: list[dict],
    final_statistics: dict,
    elapsed_seconds: float,
) -> dict:
    """Build the standardized benchmark report."""

    for result in results:
        enrich_resource_metrics(result)

    resource_comparison = compare_resource_counts(
        preflight["statistics"],
        final_statistics,
    )

    summary = summarize_results(results)

    monitoring_success = (
        all(
            item["resource_usage"] is not None
            and item["resource_usage"].get("monitoring_success", False)
            for item in results
        )
        if configuration["server_pid"] is not None
        else None
    )

    benchmark_success = (
        summary["all_requests_successful"]
        and resource_comparison["resource_counts_unchanged"]
        and monitoring_success is not False
    )

    return {
        "report_schema_version": "1.0.0",
        "benchmark_type": "recommendation_rest_api",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_success": benchmark_success,
        "configuration": configuration,
        "preflight": preflight,
        "summary": summary,
        "total_elapsed_seconds": elapsed_seconds,
        "resource_monitoring_success": monitoring_success,
        "resource_comparison": resource_comparison,
        "final_statistics": final_statistics,
        "scaling_metrics": calculate_scaling_metrics(results),
        "results": results,
        "limitations": [
            "Controlled dataset containing 20 indexed assets.",
            "Closed-loop sequential and concurrent requests.",
            "Server RSS represents sampled memory, not true peak memory.",
            "Server resource monitoring excludes PostgreSQL and clients.",
            "PyTorch thread settings are operator-reported.",
            "Ranking stability does not establish human relevance.",
            "Resource count equality does not prove data integrity.",
            "No online aesthetic inference is performed.",
        ],
    }


def save_report(
    report: dict[str, Any],
    output: Path,
) -> Path:
    """Save a JSON report without overwriting existing reports."""

    output = output.expanduser().resolve()

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    content = json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    with output.open("x", encoding="utf-8") as file:
        file.write(content)
        file.write("\n")

    return output


def print_final_summary(report: dict) -> None:
    """Display the final benchmark outcome."""

    summary = report["summary"]

    print()
    print("=" * 90)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 90)

    for key, value in summary.items():
        print(f"{key:<35}: {value}")

    print(
        "Resource counts unchanged: "
        f"{report['resource_comparison']['resource_counts_unchanged']}"
    )

    print(f"Resource monitoring success: {report['resource_monitoring_success']}")

    print(f"Benchmark success: {report['benchmark_success']}")

    if report["scaling_metrics"]:
        print()
        print("CONCURRENT SCALING")

        for item in report["scaling_metrics"]:
            print(
                f"{item['scenario']} | "
                f"clients={item['concurrent_clients']} | "
                f"speedup={item['throughput_speedup']} | "
                f"efficiency={item['scaling_efficiency_percent']}"
            )
