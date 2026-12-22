"""Log a verified paired benchmark report to a dedicated local MLflow experiment."""

import platform
import tempfile
from pathlib import Path

from visual_asset_intelligence.evaluation.benchmark_reporting import (
    ARTIFACT_NAMES,
    INDEX,
    read_hash,
    verify_report_directory,
)
from visual_asset_intelligence.mlops.tracking import DEFAULT_TRACKING_DIR

EXPERIMENT = "vai-aadb-teacher-student-cpu"


def flatten_metrics(report):
    """Export finite scalar metrics only; preserve undefined metrics as absent."""
    import math

    metrics = {}

    def walk(prefix, value):
        if isinstance(value, dict):
            for key, child in value.items():
                walk(f"{prefix}.{key}" if prefix else key, child)
        elif isinstance(value, (float, int)) and not isinstance(value, bool):
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite metric: {prefix}")
            metrics[prefix] = float(value)

    for name in ("teacher", "student"):
        item = report[name]
        for field in ("quality", "performance", "memory", "per_reference_scene"):
            walk(f"{name}.{field}", item[field])
        for field in (
            "aesthetic_parameters",
            "scene_parameters",
            "checkpoint_bytes",
            "model_load_ms",
            "image_size",
            "tta_views",
            "time_steps",
        ):
            walk(f"{name}.{field}", item[field])
    walk("tradeoff", report["tradeoff"])
    for field in ("sample_count", "manifest_count", "scene_coverage"):
        walk(field, report[field])
    scene = report["shared_scene_classification"]
    if scene:
        for field in (
            "sample_count",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "weighted_f1",
        ):
            walk(f"shared_scene.{field}", scene.get(field))
    return metrics


def record_pair(client, report, directory, artifact_uri, mlflow_version):
    """Write one paired run and verify metrics, parameters and artifact bytes."""
    index = verify_report_directory(directory, report)
    metrics = flatten_metrics(report)
    params = {
        "protocol": report["protocol"],
        "manifest_sha256": report["manifest_sha256"],
        "comparison_sha256": report["comparison_sha256"],
        "benchmark_code_sha256": report["benchmark_code_sha256"],
        "report_index_sha256": index["index_sha256"],
        "sample_count": str(report["sample_count"]),
        "full_manifest": str(report["full_manifest"]).lower(),
        "threads": str(report["threads"]),
        "selection_seed": str(report["selection_seed"]),
        "tracking_python": platform.python_version(),
        "tracking_mlflow": mlflow_version,
    }
    for model in ("teacher", "student"):
        params[f"{model}_model_version"] = report[model]["model_version"]
        params[f"{model}_pipeline_version"] = report[model]["pipeline_version"]
        params[f"{model}_evidence_sha256"] = report["source_evidence"][model]
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        experiment_id = client.create_experiment(
            EXPERIMENT, artifact_location=artifact_uri
        )
        experiment = client.get_experiment(experiment_id)
    if (
        experiment.lifecycle_stage != "active"
        or experiment.artifact_location != artifact_uri
    ):
        raise ValueError("Unexpected local experiment lifecycle or artifact location.")
    run = client.create_run(
        experiment.experiment_id,
        tags={
            "vai.scope": "paired_cpu_benchmark",
            "vai.comparison_sha256": report["comparison_sha256"],
            "vai.inference_executed": "false",
        },
        run_name=f"teacher-student-{report['comparison_sha256'][:12]}",
    )
    run_id = run.info.run_id
    try:
        for key, value in params.items():
            client.log_param(run_id, key, value)
        for key, value in metrics.items():
            client.log_metric(run_id, key, value, step=0)
        for name in (*ARTIFACT_NAMES, INDEX):
            client.log_artifact(run_id, str(directory / name))
        saved = client.get_run(run_id)
        if any(saved.data.params.get(k) != v for k, v in params.items()):
            raise RuntimeError("Paired run parameter read-back mismatch.")
        if saved.data.metrics != metrics:
            raise RuntimeError("Paired run metric read-back mismatch.")
        inventory = client.list_artifacts(run_id)
        if {item.path for item in inventory if not item.is_dir} != {
            *ARTIFACT_NAMES,
            INDEX,
        } or any(item.is_dir for item in inventory):
            raise RuntimeError("Paired run artifact inventory mismatch.")
        index_file_hash = read_hash(directory / INDEX)
        with tempfile.TemporaryDirectory() as destination:
            for name in (*ARTIFACT_NAMES, INDEX):
                local = Path(client.download_artifacts(run_id, name, destination))
                digest = index_file_hash if name == INDEX else index["files"][name]
                if read_hash(local) != digest:
                    raise RuntimeError(f"Tracked artifact byte mismatch: {name}")
        if verify_report_directory(directory, report) != index:
            raise RuntimeError("Report changed during tracking.")
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    return run_id


def log_pair(report, directory, tracking_dir=DEFAULT_TRACKING_DIR):
    # Keep MLflow optional and do not import on verify-only or plotting paths.
    try:
        import mlflow
        from mlflow import MlflowClient
    except ModuleNotFoundError as exc:
        if exc.name == "mlflow":
            raise RuntimeError(
                "Install the optional mlops extra to track a run."
            ) from exc
        raise

    root = tracking_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + (root / "mlflow.db").as_posix()
    artifact_uri = (root / "artifacts" / EXPERIMENT).as_uri()
    client = MlflowClient(tracking_uri=uri)
    return record_pair(client, report, directory, artifact_uri, mlflow.__version__)
