"""Evaluate the recommendation CLI using real subprocesses."""

import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from sqlalchemy import text

from visual_asset_intelligence.database.session import (
    create_session,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationResponse,
)

ROOT = Path(__file__).resolve().parents[1]

CLI = ROOT / "scripts" / "recommend_images.py"

OUTPUT_DIR = ROOT / "outputs"

REPORT_PATH = OUTPUT_DIR / "recommendation_cli_evaluation.json"

DEMO_PATH = OUTPUT_DIR / "recommendation_cli_integration_demo.json"

MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)

MISSING_VERSION = "cli-integration-unavailable-version"

QUERY = "A beautiful mountain landscape"

QUERY_IMAGE = "data/raw/images/1042.jpg"

QUERY_ASSET_ID = "f8c9e7a16f5f905672ea24b4f50bebeb50bc22354cf1af224037c6cbfd72cc66"

EXPECTED_HYBRID_FILES = [
    "297.jpg",
    "34.jpg",
    "790.jpg",
    "248.jpg",
    "45.jpg",
]


def database_snapshot():
    """Inspect database counts without modifying records."""

    with create_session() as session:
        database = session.scalar(text("SELECT current_database()"))

        assert database == "visual_asset_intelligence", (
            f"Unexpected database: {database}"
        )

        counts = {}

        for table in (
            "assets",
            "embedding_records",
            "aesthetic_predictions",
            "attribute_predictions",
        ):
            counts[table] = session.scalar(text(f"SELECT COUNT(*) FROM {table}"))

    return {
        "database": database,
        "counts": counts,
    }


def build_experiments():
    """Define real CLI integration scenarios."""

    text_query = [
        "--query",
        QUERY,
    ]

    image_query = [
        "--image",
        QUERY_IMAGE,
    ]

    hybrid_query = [
        *image_query,
        *text_query,
    ]

    return [
        {
            "name": "E01_text_only",
            "args": text_query,
            "candidates": 20,
            "count": 5,
        },
        {
            "name": "E02_image_only",
            "args": image_query,
            "candidates": 19,
            "count": 5,
        },
        {
            "name": "E03_hybrid",
            "args": hybrid_query,
            "candidates": 19,
            "count": 5,
            "expected_files": EXPECTED_HYBRID_FILES,
        },
        {
            "name": "E04_include_self",
            "args": [
                *image_query,
                "--include-self",
            ],
            "candidates": 20,
            "count": 5,
        },
        {
            "name": "E05_metadata_filters",
            "args": [
                *hybrid_query,
                "--image-format",
                "JPEG",
                "--orientation",
                "square",
                "--max-file-size-bytes",
                "12737",
            ],
            "candidates": 10,
            "count": 5,
        },
        {
            "name": "E06_empty_filter",
            "args": [
                *text_query,
                "--image-format",
                "PNG",
            ],
            "candidates": 0,
            "count": 0,
        },
        {
            "name": "E07_missing_retrieval_only",
            "args": [
                *hybrid_query,
                "--missing-policy",
                "retrieval_only",
            ],
            "version": MISSING_VERSION,
            "candidates": 19,
            "count": 5,
            "missing": 19,
            "excluded": 0,
        },
        {
            "name": "E08_missing_redistribute",
            "args": [
                *hybrid_query,
                "--missing-policy",
                "redistribute",
            ],
            "version": MISSING_VERSION,
            "candidates": 19,
            "count": 5,
            "missing": 19,
            "excluded": 0,
        },
        {
            "name": "E09_missing_exclude",
            "args": [
                *hybrid_query,
                "--missing-policy",
                "exclude",
            ],
            "version": MISSING_VERSION,
            "candidates": 19,
            "count": 0,
            "missing": 19,
            "excluded": 19,
        },
        {
            "name": "E10_json_file",
            "args": [
                *hybrid_query,
                "--output",
                str(DEMO_PATH),
            ],
            "candidates": 19,
            "count": 5,
            "check_file": True,
        },
        {
            "name": "E11_invalid_top_k",
            "args": [
                *text_query,
                "--top-k",
                "21",
            ],
            "exit_code": 2,
        },
        {
            "name": "E12_invalid_scene",
            "args": [
                *text_query,
                "--target-scene",
                "unknown-scene",
            ],
            "exit_code": 2,
        },
        {
            "name": "E13_missing_query",
            "args": [],
            "exit_code": 2,
        },
        {
            "name": "E14_unknown_asset",
            "args": [
                "--asset-id",
                "0" * 64,
            ],
            "exit_code": 1,
        },
        {
            "name": "E15_missing_image",
            "args": [
                "--image",
                "data/raw/images/nonexistent-cli-test.jpg",
            ],
            "exit_code": 2,
        },
    ]


def validate_response(response, experiment):
    """Validate successful CLI responses."""

    assert response.candidate_count == experiment["candidates"]

    assert response.count == experiment["count"]

    assert len(response.results) == response.count

    assert response.candidates_without_predictions == experiment.get("missing", 0)

    assert response.excluded_candidates == experiment.get("excluded", 0)

    assert (
        response.candidates_with_predictions + response.candidates_without_predictions
        == response.candidate_count
    )

    assert response.target_scene == "landscape"

    assert response.aesthetic_model_version == experiment.get(
        "version",
        MODEL_VERSION,
    )

    scores = [result.recommendation_score for result in response.results]

    assert scores == sorted(scores, reverse=True)

    asset_ids = [result.asset_id for result in response.results]

    assert len(asset_ids) == len(set(asset_ids))

    for rank, result in enumerate(
        response.results,
        start=1,
    ):
        assert result.rank == rank

        assert 0.0 <= result.recommendation_score <= 1.0

        contribution_sum = (
            result.contributions.retrieval
            + result.contributions.aesthetic
            + result.contributions.context
        )

        assert abs(contribution_sum - result.recommendation_score) < 1e-8

        weight_sum = (
            result.effective_weights.retrieval
            + result.effective_weights.aesthetic
            + result.effective_weights.context
        )

        assert abs(weight_sum - 1.0) < 1e-8

        assert result.explanation

        if experiment.get("missing", 0):
            assert not result.aesthetic_prediction_available

            assert result.effective_weights.retrieval == 1.0

            assert result.effective_weights.aesthetic == 0.0

            assert result.effective_weights.context == 0.0

        else:
            assert result.aesthetic_prediction_available

    if (
        response.query_asset_id is not None
        and "--include-self" not in experiment["args"]
    ):
        assert response.query_asset_id not in asset_ids

    if "expected_files" in experiment:
        filenames = [result.filename for result in response.results]

        assert filenames == experiment["expected_files"]


def run_experiment(experiment):
    """Execute and validate one independent CLI process."""

    command = [
        sys.executable,
        str(CLI),
        "--target-scene",
        "landscape",
        "--threads",
        "4",
        "--model-version",
        experiment.get("version", MODEL_VERSION),
        "--json",
        *experiment["args"],
    ]

    report = {
        "name": experiment["name"],
        "command": command,
        "status": "FAILED",
    }

    start = perf_counter()

    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )

        report["process_latency_ms"] = (perf_counter() - start) * 1000

        report["exit_code"] = completed.returncode

        expected_code = experiment.get("exit_code", 0)

        assert completed.returncode == expected_code, (
            f"Expected exit code {expected_code}, "
            f"received {completed.returncode}. "
            f"stderr: {completed.stderr}"
        )

        if expected_code != 0:
            assert completed.stderr.strip()

            report["stderr"] = completed.stderr

        else:
            response = RecommendationResponse.model_validate_json(completed.stdout)

            validate_response(
                response,
                experiment,
            )

            if experiment.get("check_file"):
                assert DEMO_PATH.is_file()

                saved_response = RecommendationResponse.model_validate_json(
                    DEMO_PATH.read_text(encoding="utf-8")
                )

                assert saved_response == response

            report.update(
                {
                    "candidate_count": response.candidate_count,
                    "returned_count": response.count,
                    "missing_predictions": (response.candidates_without_predictions),
                    "excluded_candidates": (response.excluded_candidates),
                    "engine_latency_ms": response.total_latency_ms,
                    "results": [
                        {
                            "filename": result.filename,
                            "asset_id": result.asset_id,
                            "score": result.recommendation_score,
                        }
                        for result in response.results
                    ],
                }
            )

        report["status"] = "PASSED"

    except (
        AssertionError,
        ValueError,
        OSError,
        subprocess.TimeoutExpired,
    ) as error:
        report["error"] = str(error)

        report["process_latency_ms"] = (perf_counter() - start) * 1000

    return report


def main():
    """Run all CLI integration experiments."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DEMO_PATH.unlink(missing_ok=True)

    before = database_snapshot()

    expected_counts = {
        "assets": 20,
        "embedding_records": 40,
        "aesthetic_predictions": 20,
        "attribute_predictions": 220,
    }

    assert before["counts"] == expected_counts, (
        f"Unexpected evaluation dataset: {before}"
    )

    experiments = build_experiments()

    reports = []

    print("=" * 90)
    print("RECOMMENDATION CLI INTEGRATION EVALUATION")
    print("=" * 90)

    print("Database:", before["database"])
    print("Dataset:", before["counts"])
    print("Experiments:", len(experiments))
    print()

    for experiment in experiments:
        print(
            f"Running {experiment['name']}...",
            flush=True,
        )

        report = run_experiment(experiment)

        reports.append(report)

        print(f"  Status: {report['status']}")

        print(f"  Exit code: {report.get('exit_code', 'N/A')}")

        print(f"  Process latency: {report['process_latency_ms']:.2f} ms")

        if "engine_latency_ms" in report:
            print(f"  Engine latency: {report['engine_latency_ms']:.2f} ms")

            print(f"  Candidates: {report['candidate_count']}")

            print(f"  Returned: {report['returned_count']}")

        if "error" in report:
            print("  Error:", report["error"])

        print()

    after = database_snapshot()

    database_unchanged = before == after

    passed = sum(report["status"] == "PASSED" for report in reports)

    failed = len(reports) - passed

    summary = {
        "total_experiments": len(reports),
        "passed": passed,
        "failed": failed,
        "database_counts_unchanged": database_unchanged,
        "database_before": before,
        "database_after": after,
        "experiments": reports,
    }

    REPORT_PATH.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("=" * 90)
    print("FINAL SUMMARY")
    print("=" * 90)

    print(f"Total experiments: {len(reports)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    print(
        "Database counts unchanged:",
        database_unchanged,
    )

    print(f"Report saved: {REPORT_PATH}")

    return 0 if failed == 0 and database_unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
