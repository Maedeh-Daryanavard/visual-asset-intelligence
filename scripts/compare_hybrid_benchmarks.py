"""Compare hybrid API benchmarks across CPU thread counts."""

import json
from pathlib import Path


def main():
    reports = {}

    for threads in [2, 4, 8]:
        path = Path(f"outputs/benchmark_hybrid_api_threads_{threads}.json")

        if not path.is_file():
            raise FileNotFoundError(path)

        reports[threads] = json.loads(path.read_text(encoding="utf-8"))

    print("\nCOLD START OBSERVATIONS")

    for threads, report in reports.items():
        print(f"\nThreads: {threads}")

        for name, metrics in report["cold_start_observations"].items():
            print(f"{name:<35}{metrics['http_latency_ms']:>10.2f} ms")

    print("\nWARM API BENCHMARKS")

    header = (
        f"{'Scenario':<28}"
        f"{'Threads':>8}"
        f"{'Mean':>10}"
        f"{'P95':>10}"
        f"{'P99':>10}"
        f"{'Req/s':>10}"
        f"{'Stable':>10}"
    )

    print(header)
    print("-" * len(header))

    for threads, report in reports.items():
        for scenario in report["scenarios"]:
            metrics = scenario["statistics"]["http_latency_ms"]

            print(
                f"{scenario['scenario']:<28}"
                f"{threads:>8}"
                f"{metrics['mean']:>10.2f}"
                f"{metrics['p95']:>10.2f}"
                f"{metrics['p99']:>10.2f}"
                f"{scenario['requests_per_second']:>10.2f}"
                f"{scenario['ranking_stability']:>10.2%}"
            )

    print("\nBEST THREAD CONFIGURATION BY SCENARIO")

    scenario_names = [scenario["scenario"] for scenario in reports[2]["scenarios"]]

    for name in scenario_names:
        candidates = []

        for threads, report in reports.items():
            scenario = next(
                item for item in report["scenarios"] if item["scenario"] == name
            )

            latency = scenario["statistics"]["http_latency_ms"]["mean"]

            candidates.append((threads, latency))

        best_threads, best_latency = min(
            candidates,
            key=lambda item: item[1],
        )

        print(f"{name:<28}{best_threads} threads | {best_latency:.2f} ms")

    print("\nFILTERING OVERHEAD")

    for threads, report in reports.items():
        print(f"\nThreads: {threads}")

        for scenario in report["scenarios"]:
            if "filtered" in scenario["scenario"]:
                stats = scenario["statistics"]

                print(
                    f"{scenario['scenario']:<28}"
                    f"SQL mean: "
                    f"{stats['filter_latency_ms']['mean']:.2f} ms"
                )


if __name__ == "__main__":
    main()
