"""Validate two model-run artifacts and replay their paired AADB comparison."""

import argparse
import json
from pathlib import Path

from scripts.benchmark_aesthetic_model import code_digest, write_json
from visual_asset_intelligence.evaluation.model_benchmark import (
    compare_runs,
    read_run,
    verified_selection,
)
from visual_asset_intelligence.mlops.evidence import canonical_digest
from visual_asset_intelligence.mlops.registry import DEFAULT_REGISTRY_DIR, ModelRegistry


def run(args):
    teacher, student = read_run(args.teacher), read_run(args.student)
    registry = ModelRegistry(args.registry_dir)
    if teacher.benchmark_code_sha256 != code_digest(Path.cwd()):
        raise ValueError("Current benchmark source differs from measured evidence.")
    for report in (teacher, student):
        if registry.get(report.registry.pipeline_version) != report.registry:
            raise ValueError("Benchmark registry evidence does not match local record.")
    dataset, samples = verified_selection(
        args.manifest, Path.cwd(), teacher.selection_seed, teacher.sample_limit
    )
    report = compare_runs(teacher, student, dataset, samples)
    report["comparison_sha256"] = canonical_digest(report)
    write_json(args.output, report, args.overwrite)
    for model in ("teacher", "student"):
        item = report[model]
        metrics = item["quality"]["overall"]
        print(model.upper())
        print("  Overall:", json.dumps(metrics))
        print("  Mean attribute SRCC:", item["quality"]["mean_attribute_srcc"])
        print("  Aesthetic parameters:", item["aesthetic_parameters"])
        print("  Mean pipeline ms:", item["performance"]["pipeline"]["mean_ms"])
        print("  Mean aesthetic ms:", item["performance"]["aesthetic"]["mean_ms"])
        print(
            "  Sampled measured peak RSS MiB:", item["memory"]["peak_measured_rss_mib"]
        )
    print("Comparison:", json.dumps(report["tradeoff"], indent=2))
    print("Images:", report["sample_count"], "/", report["manifest_count"])
    print("Full manifest:", report["full_manifest"])
    print("Report:", args.output)
    print("PAIRED MODEL BENCHMARK REPLAY PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
