"""Benchmark server startup and lazy CLIP initialization."""

import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import requests

from benchmarks.benchmark_preflight import (
    validate_dataset_statistics,
)
from benchmarks.benchmark_recommendation_api import (
    QUERY_ASSET_ID,
    build_scenarios,
    resolve_model_version,
    send_request,
    validate_observation,
)

BASE_URL = "http://127.0.0.1:8000"
THREAD_SETTINGS = (2, 4, 8)
INTEROP_THREADS = 4
TRIALS = 3
WARM_REPEATS = 20
TIMEOUT = 120

OUTPUT = Path("outputs/recommendation_api_cold_start.json")


def rss_mib(process):
    """Return current process RSS in MiB."""
    return process.memory_info().rss / (1024**2)


def wait_until_ready(process, started):
    """Wait until the server health endpoint responds."""

    deadline = started + TIMEOUT

    with requests.Session() as session:
        while time.perf_counter() < deadline:
            if process.poll() is not None:
                raise RuntimeError("Server exited before becoming ready.")

            try:
                response = session.get(
                    f"{BASE_URL}/health",
                    timeout=0.5,
                )

                if response.status_code == 200:
                    return (time.perf_counter() - started) * 1000

            except requests.RequestException:
                pass

            time.sleep(0.1)

    raise TimeoutError("Server startup timed out.")


def get_stats(session):
    """Retrieve and validate dataset statistics."""

    response = session.get(
        f"{BASE_URL}/recommendation/stats",
        timeout=TIMEOUT,
    )

    response.raise_for_status()

    return validate_dataset_statistics(response.json())


def measure_request(session, scenario):
    """Measure and validate a single HTTP request."""

    observation = send_request(
        session=session,
        base_url=BASE_URL,
        scenario=scenario,
        timeout=TIMEOUT,
    )

    validation = validate_observation(
        observation,
        scenario,
    )

    if not observation.success or not validation.valid:
        raise RuntimeError(
            f"Request failed: {scenario.name}; {observation.error}; {validation.errors}"
        )

    return observation.http_latency_ms


def stop_server(process):
    """Stop the launcher and its child processes."""

    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)

    except psutil.NoSuchProcess:
        children = []

    for child in reversed(children):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass

    _, alive = psutil.wait_procs(
        children,
        timeout=10,
    )

    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass

    psutil.wait_procs(alive, timeout=5)

    if process.poll() is None:
        process.terminate()

        try:
            process.wait(timeout=15)

        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def resolve_server_process(launcher):
    """Find the actual server process owning port 8000."""

    parent = psutil.Process(launcher.pid)

    candidates = [
        parent,
        *parent.children(recursive=True),
    ]

    for candidate in candidates:
        try:
            connections = candidate.net_connections(kind="inet")

            for connection in connections:
                if (
                    connection.status == psutil.CONN_LISTEN
                    and connection.laddr
                    and connection.laddr.port == 8000
                ):
                    return candidate

        except psutil.NoSuchProcess:
            continue

    raise RuntimeError("Could not identify the actual server process.")


def run_trial(threads, trial):
    """Execute one fresh-server cold-start experiment."""

    print()
    print("=" * 70)
    print(f"Threads: {threads} | Trial: {trial}")
    print("=" * 70)

    log_path = Path(f"outputs/cold_start_threads_{threads}_trial_{trial}.log")

    with log_path.open("w", encoding="utf-8") as log:
        started = time.perf_counter()

        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "benchmarks.run_benchmark_server",
                "--threads",
                str(threads),
                "--interop-threads",
                str(INTEROP_THREADS),
                "--port",
                "8000",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        try:
            startup_ms = wait_until_ready(
                process,
                started,
            )

            server = resolve_server_process(process)

            print(f"Launcher PID: {process.pid}")
            print(f"Actual server PID: {server.pid}")
            print(f"Server process: {server.name()}")

            initial_rss = rss_mib(server)

            with requests.Session() as session:
                before = get_stats(session)

                if before["clip_loaded"]:
                    raise RuntimeError("CLIP is already loaded.")

                model_version = resolve_model_version(before)

                scenarios = build_scenarios(
                    asset_id=QUERY_ASSET_ID,
                    model_version=model_version,
                    median_file_size=12737,
                )

                indexed_ms = measure_request(
                    session,
                    scenarios["image_only"],
                )

                after_indexed = get_stats(session)

                if after_indexed["clip_loaded"]:
                    raise RuntimeError("Indexed request unexpectedly loaded CLIP.")

                before_clip_rss = rss_mib(server)

                first_text_ms = measure_request(
                    session,
                    scenarios["text_only"],
                )

                after_text = get_stats(session)

                if not after_text["clip_loaded"]:
                    raise RuntimeError("CLIP was not loaded.")

                loaded_rss = rss_mib(server)
                if loaded_rss < 100:
                    raise RuntimeError(
                        "Unexpectedly low server RSS. Check process identification."
                    )

                warm_latencies = [
                    measure_request(
                        session,
                        scenarios["text_only"],
                    )
                    for _ in range(WARM_REPEATS)
                ]

                final = get_stats(session)

                fields = (
                    "total_assets",
                    "dinov2_vectors",
                    "clip_vectors",
                    "aesthetic_predictions",
                    "predicted_assets",
                    "attribute_predictions",
                )

                unchanged = all(before[field] == final[field] for field in fields)

                if not unchanged:
                    raise RuntimeError("Resource counts changed.")

            warm_mean = statistics.mean(warm_latencies)

            result = {
                "threads": threads,
                "interop_threads": INTEROP_THREADS,
                "trial": trial,
                "launcher_pid": process.pid,
                "server_pid": server.pid,
                "startup_ms": startup_ms,
                "first_indexed_request_ms": indexed_ms,
                "first_text_request_ms": first_text_ms,
                "warm_text_mean_ms": warm_mean,
                "warm_text_median_ms": statistics.median(warm_latencies),
                "warm_text_latencies_ms": warm_latencies,
                "cold_to_warm_ratio": (first_text_ms / warm_mean),
                "initial_rss_mib": initial_rss,
                "before_clip_rss_mib": before_clip_rss,
                "loaded_rss_mib": loaded_rss,
                "clip_loading_rss_growth_mib": (loaded_rss - before_clip_rss),
                "clip_loaded_before": False,
                "clip_loaded_after": True,
                "resource_counts_unchanged": unchanged,
                "success": True,
            }

            print(f"Server startup: {startup_ms:.2f} ms")
            print(f"First indexed: {indexed_ms:.2f} ms")
            print(f"First text: {first_text_ms:.2f} ms")
            print(f"Warm text mean: {warm_mean:.2f} ms")
            print(f"Cold/warm ratio: {result['cold_to_warm_ratio']:.2f}x")
            print(f"Initial RSS: {initial_rss:.2f} MiB")
            print(f"Loaded RSS: {loaded_rss:.2f} MiB")
            print("Trial: PASSED")

            return result

        finally:
            stop_server(process)


def main():
    """Run and aggregate all cold-start experiments."""

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    for connection in psutil.net_connections(kind="tcp"):
        if (
            connection.status == psutil.CONN_LISTEN
            and connection.laddr
            and connection.laddr.port == 8000
        ):
            raise RuntimeError("Port 8000 is already in use.")

    results = []

    for threads in THREAD_SETTINGS:
        for trial in range(1, TRIALS + 1):
            result = run_trial(
                threads,
                trial,
            )

            results.append(result)

            time.sleep(2)

    metrics = (
        "startup_ms",
        "first_indexed_request_ms",
        "first_text_request_ms",
        "warm_text_mean_ms",
        "cold_to_warm_ratio",
        "initial_rss_mib",
        "loaded_rss_mib",
        "clip_loading_rss_growth_mib",
    )

    summary = []

    for threads in THREAD_SETTINGS:
        group = [result for result in results if result["threads"] == threads]

        item = {
            "threads": threads,
            "trials": len(group),
        }

        for metric in metrics:
            values = [result[metric] for result in group]

            item[metric] = {
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "std": statistics.stdev(values),
                "min": min(values),
                "max": max(values),
            }

        summary.append(item)

    report = {
        "report_schema_version": "1.0.0",
        "benchmark_type": "recommendation_cold_start",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "thread_settings": list(THREAD_SETTINGS),
        "interop_threads": INTEROP_THREADS,
        "trials_per_setting": TRIALS,
        "warm_repeats_per_trial": WARM_REPEATS,
        "total_trials": len(results),
        "successful_trials": sum(result["success"] for result in results),
        "summary": summary,
        "results": results,
        "limitations": [
            "Process-cold, not operating-system-cold.",
            "Model files are already cached locally.",
            "Health polling introduces timing uncertainty.",
            "First text latency includes model loading and request processing.",
            "RSS values are snapshots, not peak memory.",
            "Experiments use 20 indexed assets.",
        ],
    }

    with OUTPUT.open("x", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False,
        )

    print()
    print("=" * 90)
    print("COLD-START BENCHMARK SUMMARY")
    print("=" * 90)

    for item in summary:
        print(
            f"Threads={item['threads']} | "
            f"Startup="
            f"{item['startup_ms']['mean']:.2f} ms | "
            f"First text="
            f"{item['first_text_request_ms']['mean']:.2f} ms | "
            f"Warm text="
            f"{item['warm_text_mean_ms']['mean']:.2f} ms | "
            f"RSS="
            f"{item['loaded_rss_mib']['mean']:.2f} MiB"
        )

    print(f"Successful trials: {report['successful_trials']}/{report['total_trials']}")

    print(f"Report saved: {OUTPUT}")


if __name__ == "__main__":
    main()
