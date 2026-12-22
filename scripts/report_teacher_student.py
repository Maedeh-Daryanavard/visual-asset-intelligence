"""Replay paired benchmark evidence, render figures and optionally track locally."""

import argparse
from pathlib import Path

from scripts.benchmark_aesthetic_model import code_digest
from visual_asset_intelligence.evaluation.benchmark_reporting import (
    generate_report,
    read_json,
    replay_comparison,
    verify_report_directory,
)
from visual_asset_intelligence.evaluation.model_benchmark import (
    read_run,
    verified_selection,
)
from visual_asset_intelligence.mlops.benchmark_tracking import (
    EXPERIMENT,
    log_pair,
)
from visual_asset_intelligence.mlops.registry import DEFAULT_REGISTRY_DIR, ModelRegistry
from visual_asset_intelligence.mlops.tracking import DEFAULT_TRACKING_DIR


def run(args):
    teacher, student = read_run(args.teacher), read_run(args.student)
    if teacher.benchmark_code_sha256 != code_digest(Path.cwd()):
        raise ValueError("Current benchmark source differs from measured evidence.")
    registry = ModelRegistry(args.registry_dir)
    for evidence in (teacher, student):
        if registry.get(evidence.registry.pipeline_version) != evidence.registry:
            raise ValueError("Benchmark registry evidence does not match local record.")
    dataset, samples = verified_selection(
        args.manifest, Path.cwd(), teacher.selection_seed, teacher.sample_limit
    )
    report = replay_comparison(
        read_json(args.comparison), teacher, student, dataset, samples
    )
    print("Comparison SHA256:", report["comparison_sha256"])
    print("Images:", report["sample_count"], "/", report["manifest_count"])
    print("Full manifest:", report["full_manifest"])
    if args.verify_only:
        print("BENCHMARK REPORT EVIDENCE VERIFIED (NO MODEL OR MLFLOW LOADING)")
        return
    if args.output_dir is None:
        raise ValueError("--output-dir is required for reporting or tracking.")
    if args.track:
        index = verify_report_directory(args.output_dir, report)
        print("Report index SHA256:", index["index_sha256"])
        run_id = log_pair(report, args.output_dir, args.tracking_dir)
        print("MLflow experiment:", EXPERIMENT)
        print("MLflow run ID:", run_id)
        print("PAIRED BENCHMARK MLFLOW TRACKING PASSED")
        return
    index = generate_report(args.output_dir, report, teacher, student, dataset)
    print("Report index SHA256:", index["index_sha256"])
    print("Report directory:", args.output_dir)
    print("Verified artifacts:", len(index["files"]))
    print("PAIRED BENCHMARK REPORT GENERATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--tracking-dir", type=Path, default=DEFAULT_TRACKING_DIR)
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--track", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
