"""Orchestrate the manifest-based evaluation pipeline."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.datasets.manifest import verify_manifest

EVALUATION_DB = "visual_asset_intelligence_evaluation"
EVALUATION_ROOT = Path("outputs/evaluation")


def run_stage(
    name: str,
    module: str,
    arguments: list[str],
    environment: dict[str, str],
) -> dict:
    """Execute one pipeline stage and fail on errors."""
    print(f"\n{'=' * 60}", flush=True)
    print(f"STAGE: {name}", flush=True)
    print("=" * 60, flush=True)

    started = perf_counter()

    subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            *arguments,
        ],
        env=environment,
        check=True,
    )

    elapsed = perf_counter() - started

    print(f"{name}: PASSED ({elapsed:.2f}s)", flush=True)

    return {
        "stage": name,
        "status": "passed",
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare an evaluation dataset.")

    parser.add_argument("--manifest", type=Path, required=True)

    parser.add_argument(
        "--run-name",
        choices=("pilot_100", "test_872"),
        required=True,
    )

    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)

    args = parser.parse_args()

    if args.threads <= 0 or args.batch_size <= 0:
        parser.error("Threads and batch size must be positive.")

    manifest = verify_manifest(
        args.manifest,
        Path(".").resolve(),
    )

    count = manifest["sample_size"]

    expected_count = {
        "pilot_100": 100,
        "test_872": 872,
    }[args.run_name]

    if count != expected_count:
        raise ValueError("Manifest size does not match run name.")

    environment = os.environ.copy()
    environment["VAI_DB_NAME"] = EVALUATION_DB

    output = EVALUATION_ROOT / args.run_name
    cache = EVALUATION_ROOT / "cache"
    storage = EVALUATION_ROOT / "vector_store"

    output.mkdir(parents=True, exist_ok=True)

    report_path = output / "pipeline_report.json"

    report = {
        "run_name": args.run_name,
        "manifest": str(args.manifest),
        "manifest_sha256": manifest["manifest_sha256"],
        "asset_count": count,
        "database": EVALUATION_DB,
        "vector_storage": str(storage),
        "status": "running",
        "stages": [],
    }

    def save_report():
        report_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

    started = perf_counter()

    save_report()

    try:
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from sqlalchemy import text; "
                    "from visual_asset_intelligence.database.session "
                    "import get_engine; "
                    "c = get_engine().connect(); "
                    "db = c.execute(text('SELECT current_database()'))"
                    ".scalar(); "
                    "c.close(); "
                    f"assert db == '{EVALUATION_DB}', db; "
                    "print('Database verified:', db)"
                ),
            ],
            env=environment,
            check=True,
        )

        stages = [
            (
                "Manifest ingestion",
                "scripts.ingest_manifest",
                [
                    "--manifest",
                    str(args.manifest),
                    "--output",
                    str(output / "image_metadata.json"),
                ],
            )
        ]

        for model in ("dinov2", "clip"):
            stages.append(
                (
                    f"{model} embedding extraction",
                    "scripts.extract_manifest_embeddings",
                    [
                        "--manifest",
                        str(args.manifest),
                        "--model",
                        model,
                        "--output-dir",
                        str(output / model),
                        "--cache-dir",
                        str(cache / model),
                        "--batch-size",
                        str(args.batch_size),
                        "--threads",
                        str(args.threads),
                    ],
                )
            )

        stages.extend(
            [
                (
                    "DINOv2 indexing",
                    "scripts.index_embeddings",
                    [
                        "--input-dir",
                        str(output / "dinov2"),
                        "--storage",
                        str(storage),
                    ],
                ),
                (
                    "CLIP indexing",
                    "scripts.index_clip_embeddings",
                    [
                        "--input-dir",
                        str(output / "clip"),
                        "--storage",
                        str(storage),
                    ],
                ),
                (
                    "DINOv2 metadata synchronization",
                    "scripts.sync_metadata",
                    [
                        "--metadata",
                        str(output / "image_metadata.json"),
                        "--storage",
                        str(storage),
                    ],
                ),
                (
                    "CLIP metadata synchronization",
                    "scripts.sync_clip_metadata",
                    [
                        "--metadata",
                        str(output / "image_metadata.json"),
                        "--storage",
                        str(storage),
                    ],
                ),
                (
                    "Scene-aware IAQA prediction",
                    "scripts.predict_aesthetics",
                    [
                        "--manifest",
                        str(args.manifest),
                        "--limit",
                        str(count),
                        "--threads",
                        str(args.threads),
                    ],
                ),
            ]
        )

        for name, module, arguments in stages:
            report["current_stage"] = name
            save_report()

            result = run_stage(
                name,
                module,
                arguments,
                environment,
            )

            report["stages"].append(result)
            save_report()

        report["status"] = "passed"

    except BaseException as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise

    finally:
        report["elapsed_seconds"] = perf_counter() - started
        save_report()

    print("\nPIPELINE COMPLETED")
    print("Assets:", count)
    print("Report:", report_path)
    print(f"Elapsed: {report['elapsed_seconds']:.2f}s")


if __name__ == "__main__":
    main()
