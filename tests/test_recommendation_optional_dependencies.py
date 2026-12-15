"""Tests for optional dependency compatibility."""

import json
import subprocess
import sys
import textwrap

import pytest

PROBE_SCRIPT = textwrap.dedent(
    """
    import importlib.abc
    import json
    import sys

    blocked_module = sys.argv[1]


    class DependencyBlocker(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname,
            path=None,
            target=None,
        ):
            if blocked_module and (
                fullname == blocked_module
                or fullname.startswith(
                    blocked_module + "."
                )
            ):
                raise ModuleNotFoundError(
                    f"Simulated missing dependency: {fullname}",
                    name=fullname,
                )

            return None


    sys.meta_path.insert(
        0,
        DependencyBlocker(),
    )

    from fastapi.testclient import TestClient
    from visual_asset_intelligence.main import app

    with TestClient(app) as client:
        health = client.get("/health")
        root = client.get("/")
        configuration = client.get(
            "/recommendation/config"
        )

        paths = client.get(
            "/openapi.json"
        ).json()["paths"]

        result = {
            "health_status": health.status_code,
            "root_status": root.status_code,
            "config_status": configuration.status_code,
            "manager_available": (
                getattr(
                    app.state,
                    "vector_store_manager",
                    None,
                )
                is not None
            ),
            "engine_available": (
                getattr(
                    app.state,
                    "recommendation_engine",
                    None,
                )
                is not None
            ),
            "recommendation_registered": (
                "/recommendation/recommend" in paths
            ),
            "statistics_registered": (
                "/recommendation/stats" in paths
            ),
            "configuration_registered": (
                "/recommendation/config" in paths
            ),
        }

    result["manager_cleared"] = (
        getattr(
            app.state,
            "vector_store_manager",
            None,
        )
        is None
    )

    result["engine_cleared"] = (
        getattr(
            app.state,
            "recommendation_engine",
            None,
        )
        is None
    )

    print(
        "PROBE_RESULT=" + json.dumps(result)
    )
    """
)


def run_probe(tmp_path, blocked_module=""):
    """Run an isolated Python interpreter."""

    return subprocess.run(
        [
            sys.executable,
            "-c",
            PROBE_SCRIPT,
            blocked_module,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


def parse_probe_result(process):
    """Extract structured output from a successful probe."""

    assert process.returncode == 0, (
        f"Probe failed.\\nSTDOUT:\\n{process.stdout}\\nSTDERR:\\n{process.stderr}"
    )

    results = [
        line.removeprefix("PROBE_RESULT=")
        for line in process.stdout.splitlines()
        if line.startswith("PROBE_RESULT=")
    ]

    assert len(results) == 1

    return json.loads(results[0])


@pytest.mark.parametrize(
    "dependency",
    [
        "qdrant_client",
        "numpy",
    ],
)
def test_missing_vector_dependency(
    tmp_path,
    dependency,
):
    process = run_probe(
        tmp_path,
        blocked_module=dependency,
    )

    result = parse_probe_result(process)

    assert result["health_status"] == 200
    assert result["root_status"] == 200

    assert result["manager_available"] is False
    assert result["engine_available"] is False

    assert result["recommendation_registered"] is False
    assert result["statistics_registered"] is False
    assert result["configuration_registered"] is False

    assert result["config_status"] == 404

    assert result["manager_cleared"] is True
    assert result["engine_cleared"] is True


@pytest.mark.parametrize(
    "dependency",
    [
        "sqlalchemy",
        "psycopg",
        "pydantic_settings",
    ],
)
def test_missing_database_dependency(
    tmp_path,
    dependency,
):
    pytest.importorskip("qdrant_client")
    pytest.importorskip("numpy")

    process = run_probe(
        tmp_path,
        blocked_module=dependency,
    )

    result = parse_probe_result(process)

    assert result["health_status"] == 200
    assert result["root_status"] == 200

    assert result["manager_available"] is True
    assert result["engine_available"] is False

    assert result["recommendation_registered"] is False
    assert result["statistics_registered"] is False
    assert result["configuration_registered"] is False

    assert result["config_status"] == 404

    assert result["manager_cleared"] is True
    assert result["engine_cleared"] is True


def test_all_recommendation_dependencies_available(
    tmp_path,
):
    for dependency in (
        "numpy",
        "qdrant_client",
        "sqlalchemy",
        "psycopg",
        "pydantic_settings",
    ):
        pytest.importorskip(dependency)

    process = run_probe(tmp_path)

    result = parse_probe_result(process)

    assert result["health_status"] == 200
    assert result["root_status"] == 200
    assert result["config_status"] == 200

    assert result["manager_available"] is True
    assert result["engine_available"] is True

    assert result["recommendation_registered"] is True
    assert result["statistics_registered"] is True
    assert result["configuration_registered"] is True

    assert result["manager_cleared"] is True
    assert result["engine_cleared"] is True


def test_unexpected_internal_import_error_is_not_hidden(
    tmp_path,
):
    for dependency in (
        "numpy",
        "qdrant_client",
        "sqlalchemy",
        "psycopg",
        "pydantic_settings",
    ):
        pytest.importorskip(dependency)

    blocked_module = "visual_asset_intelligence.recommendation.engine"

    process = run_probe(
        tmp_path,
        blocked_module=blocked_module,
    )

    assert process.returncode != 0

    assert "ModuleNotFoundError" in process.stderr
    assert blocked_module in process.stderr

    assert "PROBE_RESULT=" not in process.stdout
