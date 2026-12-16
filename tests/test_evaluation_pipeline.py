"""Tests for evaluation pipeline orchestration."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "prepare_evaluation_pipeline.py"
)

SPEC = importlib.util.spec_from_file_location(
    "evaluation_pipeline",
    SCRIPT_PATH,
)

pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


EXPECTED_MODULES = [
    "scripts.ingest_manifest",
    "scripts.extract_manifest_embeddings",
    "scripts.extract_manifest_embeddings",
    "scripts.index_embeddings",
    "scripts.index_clip_embeddings",
    "scripts.sync_metadata",
    "scripts.sync_clip_metadata",
    "scripts.predict_aesthetics",
]


@pytest.fixture
def configured_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "EVALUATION_ROOT",
        tmp_path / "evaluation",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--manifest",
            "test_manifest.json",
            "--run-name",
            "pilot_100",
            "--threads",
            "4",
            "--batch-size",
            "4",
        ],
    )

    verifier = Mock(
        return_value={
            "sample_size": 100,
            "manifest_sha256": "a" * 64,
        }
    )

    monkeypatch.setattr(
        pipeline,
        "verify_manifest",
        verifier,
    )

    runner = Mock()

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        runner,
    )

    report_path = tmp_path / "evaluation" / "pilot_100" / "pipeline_report.json"

    return runner, verifier, report_path


def test_successful_pipeline(configured_pipeline):
    runner, _, report_path = configured_pipeline

    pipeline.main()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["status"] == "passed"
    assert report["asset_count"] == 100
    assert len(report["stages"]) == 8

    assert all(stage["status"] == "passed" for stage in report["stages"])

    assert runner.call_count == 9


def test_stage_execution_order(configured_pipeline):
    runner, _, _ = configured_pipeline

    pipeline.main()

    modules = [call.args[0][2] for call in runner.call_args_list[1:]]

    assert modules == EXPECTED_MODULES


def test_database_environment_isolation(configured_pipeline, monkeypatch):
    runner, _, _ = configured_pipeline

    monkeypatch.setenv(
        "VAI_DB_NAME",
        "visual_asset_intelligence",
    )

    pipeline.main()

    for call in runner.call_args_list:
        environment = call.kwargs["env"]

        assert environment["VAI_DB_NAME"] == ("visual_asset_intelligence_evaluation")

        assert call.kwargs["check"] is True

    assert os.environ["VAI_DB_NAME"] == ("visual_asset_intelligence")


def test_stage_failure_stops_pipeline(configured_pipeline):
    runner, _, report_path = configured_pipeline

    runner.side_effect = [
        None,
        None,
        subprocess.CalledProcessError(1, ["failed-stage"]),
    ]

    with pytest.raises(subprocess.CalledProcessError):
        pipeline.main()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["status"] == "failed"
    assert "error" in report
    assert len(report["stages"]) == 1

    assert report["current_stage"] == ("dinov2 embedding extraction")

    assert runner.call_count == 3


def test_database_verification_failure(configured_pipeline):
    runner, _, report_path = configured_pipeline

    runner.side_effect = subprocess.CalledProcessError(1, ["database-verification"])

    with pytest.raises(subprocess.CalledProcessError):
        pipeline.main()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["status"] == "failed"
    assert report["stages"] == []

    assert runner.call_count == 1


def test_manifest_size_mismatch(configured_pipeline):
    runner, verifier, _ = configured_pipeline

    verifier.return_value["sample_size"] = 872

    with pytest.raises(ValueError, match="Manifest size"):
        pipeline.main()

    runner.assert_not_called()


def test_invalid_manifest_stops_pipeline(configured_pipeline):
    runner, verifier, _ = configured_pipeline

    verifier.side_effect = ValueError("Invalid manifest")

    with pytest.raises(ValueError, match="Invalid manifest"):
        pipeline.main()

    runner.assert_not_called()


def test_iaqa_receives_manifest_and_limit(configured_pipeline):
    runner, _, _ = configured_pipeline

    pipeline.main()

    command = runner.call_args_list[-1].args[0]

    assert command[2] == "scripts.predict_aesthetics"

    assert command[command.index("--manifest") + 1] == "test_manifest.json"

    assert command[command.index("--limit") + 1] == "100"


def test_invalid_threads(configured_pipeline, monkeypatch):
    runner, _, _ = configured_pipeline

    arguments = list(sys.argv)
    arguments[arguments.index("--threads") + 1] = "0"

    monkeypatch.setattr(sys, "argv", arguments)

    with pytest.raises(SystemExit) as error:
        pipeline.main()

    assert error.value.code == 2

    runner.assert_not_called()
