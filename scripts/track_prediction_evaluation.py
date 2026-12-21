"""Track verified historical AADB aggregate prediction metrics locally."""

import argparse
import json
from pathlib import Path

from visual_asset_intelligence.mlops.evidence import (
    prepare_evidence,
    verify_reproduction,
)
from visual_asset_intelligence.mlops.registry import (
    DEFAULT_REGISTRY_DIR,
    ModelRegistry,
    build_teacher_record,
)
from visual_asset_intelligence.mlops.tracking import (
    DEFAULT_TRACKING_DIR,
    log_evidence,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pipeline-version", required=True)
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--tracking-dir", type=Path, default=DEFAULT_TRACKING_DIR)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--compare-report", type=Path)
    args = parser.parse_args()
    # The current weights/source files must still match the pinned registry
    # reference. They are read as bytes, not deserialized.
    registry = ModelRegistry(args.registry_dir)
    record = registry.verify(args.pipeline_version, build_teacher_record(Path.cwd()))
    evidence = prepare_evidence(args.report, args.manifest, Path.cwd(), record)
    if args.compare_report:
        comparison = prepare_evidence(
            args.compare_report, args.manifest, Path.cwd(), record
        )
        verify_reproduction(evidence, comparison)
        print("INDEPENDENT REPORT AGGREGATES MATCH")
        print("Comparison evidence SHA256:", comparison["evidence_sha256"])
    print("Evidence SHA256:", evidence["evidence_sha256"])
    print("Model version:", evidence["model_version"])
    print("Registry reference:", evidence["registry_pipeline_version"])
    print("Pipeline provenance:", evidence["pipeline_provenance"])
    print("Metrics:", json.dumps(evidence["metrics"], sort_keys=True))
    if args.verify_only:
        print("EVALUATION EVIDENCE VERIFIED (NO MLFLOW OR MODEL LOADING)")
        return
    run_id = log_evidence(evidence, args.tracking_dir)
    print("MLflow run ID:", run_id)
    print("MLFLOW EVALUATION TRACKING PASSED")


if __name__ == "__main__":
    main()
