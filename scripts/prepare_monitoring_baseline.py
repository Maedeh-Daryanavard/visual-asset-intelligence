"""Build or verify a local drift baseline without loading model weights."""

import argparse
from pathlib import Path

from scripts.benchmark_aesthetic_model import code_digest
from visual_asset_intelligence.evaluation.benchmark_reporting import read_json
from visual_asset_intelligence.evaluation.model_benchmark import (
    read_run,
    verified_selection,
)
from visual_asset_intelligence.mlops.drift_baseline import (
    build_baseline,
    read_baseline,
    write_baseline,
)
from visual_asset_intelligence.mlops.registry import DEFAULT_REGISTRY_DIR, ModelRegistry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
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
    baseline = build_baseline(
        teacher, student, dataset, samples, read_json(args.comparison)
    )
    if args.verify_only:
        if read_baseline(args.output) != baseline:
            raise ValueError(
                "Saved baseline differs from independently replayed evidence."
            )
    else:
        write_baseline(args.output, baseline)
    print("Comparison SHA256:", baseline.comparison_sha256)
    print("Baseline SHA256:", baseline.baseline_sha256)
    print("Reference images per model:", baseline.manifest_count)
    for item in baseline.models:
        print(f"{item.model}: {item.model_version}; {item.sample_count} samples")
    print("DRIFT BASELINE EVIDENCE VERIFIED (NO MODEL OR MLFLOW LOADING)")


if __name__ == "__main__":
    main()
