"""Optional local MLflow tracking; no model loading or database queries."""

import platform
from pathlib import Path

DEFAULT_TRACKING_DIR = Path("outputs/mlops/tracking")
EXPERIMENT = "vai-aadb-stored-predictions"


def local_locations(directory: Path) -> tuple[str, str]:
    root = directory.resolve()
    return (
        "sqlite:///" + (root / "mlflow.db").as_posix(),
        (root / "artifacts" / EXPERIMENT).as_uri(),
    )


def log_evidence(evidence: dict, directory: Path) -> str:
    """Log one immutable evidence snapshot per attempt and verify the saved run."""
    # Do not import MLflow from the base API, model registry or verify-only path.
    try:
        import mlflow
        from mlflow import MlflowClient
    except ModuleNotFoundError as exc:
        if exc.name == "mlflow":
            raise RuntimeError(
                "Install the optional mlops extra to track a run."
            ) from exc
        raise

    tracking_uri, artifact_uri = local_locations(directory)
    directory.resolve().mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=tracking_uri)
    return record_run(client, evidence, artifact_uri, mlflow.__version__)


def record_run(client, evidence: dict, artifact_uri: str, mlflow_version: str) -> str:
    """Use a supplied client so the logging contract is testable without MLflow."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        experiment_id = client.create_experiment(
            EXPERIMENT, artifact_location=artifact_uri
        )
        experiment = client.get_experiment(experiment_id)
    if experiment.lifecycle_stage != "active":
        raise ValueError("The tracking experiment is not active.")
    if experiment.artifact_location != artifact_uri:
        raise ValueError(
            "Unexpected artifact location; use a new local tracking store."
        )

    params = {
        name: str(evidence[name])
        for name in (
            "schema_version",
            "evaluation_type",
            "pipeline_provenance",
            "dataset",
            "split",
            "manifest_sha256",
            "source_report_sha256",
            "model_version",
            "registry_pipeline_version",
            "evidence_sha256",
        )
    }
    params.update(
        tracking_python=platform.python_version(), tracking_mlflow=mlflow_version
    )
    tags = {
        "vai.evidence_sha256": evidence["evidence_sha256"],
        "vai.scope": "aggregate_stored_predictions",
        "vai.pipeline_provenance": evidence["pipeline_provenance"],
        "vai.inference_executed": "false",
    }
    # Explicitly record each attempt, including repeated evidence, to support
    # reproduction checks via the evidence fingerprint rather than run count.
    run = client.create_run(
        experiment.experiment_id,
        tags=tags,
        run_name=f"teacher-{evidence['evidence_sha256'][:12]}",
    )
    run_id = run.info.run_id
    try:
        for name, value in params.items():
            client.log_param(run_id, name, value)
        for name, value in evidence["metrics"].items():
            client.log_metric(run_id, name, value, step=0)
        client.log_dict(run_id, evidence, "evidence.json")
        saved = client.get_run(run_id)
        if any(saved.data.params.get(k) != v for k, v in params.items()):
            raise RuntimeError("Tracked parameter read-back mismatch.")
        if saved.data.metrics != evidence["metrics"]:
            raise RuntimeError("Tracked metric read-back mismatch.")
        if not any(
            row.path == "evidence.json" and not row.is_dir
            for row in client.list_artifacts(run_id)
        ):
            raise RuntimeError("Tracked evidence artifact is missing.")
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    return run_id
