"""Environment validation for recommendation API benchmarks."""

import platform
import re
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil
import requests

from visual_asset_intelligence.schemas.recommendation_system import (
    RecommendationConfigResponse,
    RecommendationStatsResponse,
)

EXPECTED_MODEL_NAME = "scene-aware-vit"

EXPECTED_DATASET_STATISTICS = {
    "total_assets": 20,
    "dinov2_vectors": 20,
    "clip_vectors": 20,
    "aesthetic_predictions": 20,
    "predicted_assets": 20,
    "attribute_predictions": 220,
    "aesthetic_coverage_percent": 100.0,
}

TRACKED_PACKAGES = (
    "torch",
    "numpy",
    "transformers",
    "fastapi",
    "uvicorn",
    "starlette",
    "requests",
    "httpx",
    "psutil",
    "qdrant-client",
    "sqlalchemy",
    "psycopg",
    "pydantic",
)


class PreflightError(RuntimeError):
    """Raised when the benchmark environment is invalid."""


def validate_base_url(base_url: str) -> str:
    """Validate and normalize the API base URL."""

    normalized = base_url.strip().rstrip("/")

    parsed = urlparse(normalized)

    if parsed.scheme not in ("http", "https"):
        raise PreflightError("Invalid API URL scheme.")

    if not parsed.hostname:
        raise PreflightError("API URL must contain a hostname.")

    if parsed.username or parsed.password:
        raise PreflightError("Credentials must not be embedded in the API URL.")

    if parsed.query or parsed.fragment:
        raise PreflightError("API URL must not contain a query or fragment.")

    try:
        _ = parsed.port
    except ValueError as exc:
        raise PreflightError("Invalid API port.") from exc

    return normalized


def fetch_json(
    session: requests.Session,
    base_url: str,
    endpoint: str,
    timeout: float,
) -> dict[str, Any]:
    """Fetch and validate an API JSON response."""

    url = f"{base_url.rstrip('/')}{endpoint}"

    try:
        response = session.get(
            url,
            timeout=timeout,
        )

        response.raise_for_status()

        data = response.json()

    except (requests.RequestException, ValueError) as exc:
        raise PreflightError(f"Preflight request failed for {endpoint}: {exc}") from exc

    if not isinstance(data, dict):
        raise PreflightError(f"Expected a JSON object from {endpoint}.")

    return data


def validate_server_health(
    session: requests.Session,
    base_url: str,
    timeout: float,
) -> dict[str, Any]:
    """Verify that the API server is responding."""

    health = fetch_json(
        session,
        base_url,
        "/health",
        timeout,
    )

    status = str(health.get("status", "")).lower()

    if status not in {"ok", "healthy"}:
        raise PreflightError(f"Unexpected server health status: {status!r}")

    return health


def validate_api_configuration(
    data: dict[str, Any],
) -> dict[str, Any]:
    """Verify the recommendation API configuration."""

    try:
        config = RecommendationConfigResponse.model_validate(data)

    except ValueError as exc:
        raise PreflightError(f"Invalid API configuration: {exc}") from exc

    expected_modes = {
        "text",
        "indexed_image",
        "hybrid",
    }

    if set(config.supported_query_modes) != expected_modes:
        raise PreflightError("Unexpected supported query modes.")

    if config.default_top_k != 5:
        raise PreflightError("Unexpected default top_k.")

    if config.default_candidate_k != 20:
        raise PreflightError("Unexpected candidate count.")

    if config.default_rrf_k != 60:
        raise PreflightError("Unexpected RRF constant.")

    if len(config.supported_scenes) != 10:
        raise PreflightError("Unexpected scene count.")

    if config.online_aesthetic_inference:
        raise PreflightError("Online aesthetic inference must be disabled.")

    if not config.metadata_filtering_supported:
        raise PreflightError("Metadata filtering is unavailable.")

    if not config.ranking_explanations_supported:
        raise PreflightError("Ranking explanations are unavailable.")

    return config.model_dump(mode="json")


def validate_dataset_statistics(
    data: dict[str, Any],
) -> dict[str, Any]:
    """Verify the controlled benchmark dataset."""

    try:
        statistics = RecommendationStatsResponse.model_validate(data)

    except ValueError as exc:
        raise PreflightError(f"Invalid recommendation statistics: {exc}") from exc

    for field, expected in EXPECTED_DATASET_STATISTICS.items():
        actual = getattr(statistics, field)

        if actual != expected:
            raise PreflightError(
                f"Dataset mismatch for {field}: expected {expected}, received {actual}."
            )

    return statistics.model_dump(mode="json")


def resolve_aesthetic_model_version(
    statistics: dict[str, Any],
    requested_version: str | None = None,
) -> str:
    """Resolve and verify the stored aesthetic model version."""

    models = [
        model
        for model in statistics["available_aesthetic_models"]
        if model["model_name"] == EXPECTED_MODEL_NAME
    ]

    if requested_version is not None:
        models = [
            model for model in models if model["model_version"] == requested_version
        ]

    if len(models) != 1:
        raise PreflightError(
            "Expected exactly one matching aesthetic model "
            f"version, found {len(models)}."
        )

    model = models[0]

    if model["predicted_assets"] != 20:
        raise PreflightError("The selected model does not cover all assets.")

    if model["coverage_percent"] != 100.0:
        raise PreflightError("The selected model has incomplete coverage.")

    return model["model_version"]


def validate_asset_id(asset_id: str) -> None:
    """Validate the indexed query asset identifier."""

    if re.fullmatch(r"[a-f0-9]{64}", asset_id) is None:
        raise PreflightError(
            "Asset ID must contain 64 lowercase hexadecimal characters."
        )


def validate_server_process(
    server_pid: int | None,
    base_url: str,
) -> dict[str, Any] | None:
    """Verify that the monitored process owns the API listening port."""

    if server_pid is None:
        return None

    parsed = urlparse(base_url)

    if parsed.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        raise PreflightError("PID monitoring requires a local API server.")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        process = psutil.Process(server_pid)

        if not process.is_running():
            raise PreflightError("Server process is not running.")

        connections = process.net_connections(kind="inet")

        listening_ports = {
            connection.laddr.port
            for connection in connections
            if connection.status == psutil.CONN_LISTEN and connection.laddr
        }

        if port not in listening_ports:
            raise PreflightError(
                f"Process {server_pid} does not own the API listening port {port}."
            )

        return {
            "pid": process.pid,
            "name": process.name(),
            "creation_time": process.create_time(),
            "status": process.status(),
            "listening_port": port,
            "process_threads": process.num_threads(),
            "rss_mib": process.memory_info().rss / (1024**2),
            "port_ownership_verified": True,
        }

    except psutil.Error as exc:
        raise PreflightError(f"Server process validation failed: {exc}") from exc


def validate_output_path(output: Path) -> str:
    """Verify that the report directory is writable."""

    output = output.expanduser().resolve()

    if output.suffix.lower() != ".json":
        raise PreflightError("Output must be a JSON file.")

    if output.exists():
        raise PreflightError(
            f"Output already exists: {output}. Choose a new report filename."
        )

    try:
        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with tempfile.TemporaryFile(dir=output.parent):
            pass

    except OSError as exc:
        raise PreflightError(f"Output directory is not writable: {exc}") from exc

    return str(output)


def collect_environment_metadata() -> dict[str, Any]:
    """Collect reproducibility information without loading AI models."""

    packages = {}

    for package in TRACKED_PACKAGES:
        try:
            packages[package] = version(package)

        except PackageNotFoundError:
            packages[package] = None

    memory = psutil.virtual_memory()

    frequency = psutil.cpu_freq()

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "hardware": {
            "physical_cpu_cores": psutil.cpu_count(logical=False),
            "logical_cpu_cores": psutil.cpu_count(logical=True),
            "max_cpu_frequency_mhz": (frequency.max if frequency is not None else None),
            "total_memory_gib": memory.total / (1024**3),
            "available_memory_gib": memory.available / (1024**3),
        },
        "package_versions": packages,
    }


def run_preflight(
    base_url: str,
    asset_id: str,
    output: Path,
    requested_model_version: str | None = None,
    server_pid: int | None = None,
    server_threads: int | None = None,
    server_interop_threads: int | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Validate the complete benchmark environment."""

    print("\nRunning environment preflight...")

    base_url = validate_base_url(base_url)

    validate_asset_id(asset_id)

    print("[PASS] API URL and asset ID format")

    with requests.Session() as session:
        health = validate_server_health(
            session,
            base_url,
            timeout,
        )

        print("[PASS] Server health")

        configuration = validate_api_configuration(
            fetch_json(
                session,
                base_url,
                "/recommendation/config",
                timeout,
            )
        )

        print("[PASS] Recommendation configuration")

        statistics = validate_dataset_statistics(
            fetch_json(
                session,
                base_url,
                "/recommendation/stats",
                timeout,
            )
        )

        print("[PASS] Dataset and vector statistics")

    model_version = resolve_aesthetic_model_version(
        statistics,
        requested_model_version,
    )

    print("[PASS] Aesthetic model version and coverage")

    process = validate_server_process(
        server_pid,
        base_url,
    )

    if process is not None:
        print("[PASS] Server PID and listening port")
    else:
        print("[SKIP] Server process monitoring disabled")

    output_path = validate_output_path(output)

    print("[PASS] Output directory")

    environment = collect_environment_metadata()

    print("[PASS] Environment metadata")

    result = {
        "preflight_success": True,
        "base_url": base_url,
        "asset_id": asset_id,
        "asset_id_format_validated": True,
        "asset_existence_verified": False,
        "health": health,
        "configuration": configuration,
        "statistics": statistics,
        "aesthetic_model_name": EXPECTED_MODEL_NAME,
        "aesthetic_model_version": model_version,
        "clip_loaded_before_benchmark": statistics["clip_loaded"],
        "server_process": process,
        "server_runtime": {
            "torch_threads": server_threads,
            "torch_interop_threads": server_interop_threads,
            "thread_settings_source": "operator_reported",
            "thread_settings_verified": False,
        },
        "output_path": output_path,
        "environment": environment,
    }

    print("\nEnvironment preflight: PASSED")

    return result
