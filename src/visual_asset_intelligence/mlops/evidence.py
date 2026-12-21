"""Bounded aggregate evidence from the stored AADB prediction evaluation.

Historical reports identify a checkpoint, not a fully observed inference
pipeline. The registry record is a retrospective reference, not proof that
all its components produced the recorded predictions.
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS
from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.mlops.registry import (
    LegacyVersion,
    ModelRecord,
    Sha256,
    StrictRecord,
)

MAX_REPORT_BYTES = 256 * 1024
Correlation = Annotated[float, Field(ge=-1.000000000001, le=1.000000000001)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class Regression(StrictRecord):
    sample_count: int = Field(gt=0)
    srcc: Correlation | None
    plcc: Correlation | None
    mae: float = Field(ge=0, allow_inf_nan=False)
    rmse: float = Field(ge=0, allow_inf_nan=False)
    bias: Finite


class SceneMetrics(StrictRecord):
    sample_count: int = Field(gt=0)
    accuracy: Fraction
    balanced_accuracy: Fraction
    macro_f1: Fraction
    weighted_f1: Fraction
    labels: list[str]
    confusion_matrix: list[list[Annotated[int, Field(ge=0)]]]
    per_class: dict  # Aggregate sklearn report; excluded from tracking artifacts.

    @model_validator(mode="after")
    def verify_confusion(self):
        size = len(SCENE_LABELS)
        if tuple(self.labels) != SCENE_LABELS:
            raise ValueError("Unexpected scene labels.")
        if len(self.confusion_matrix) != size or any(
            len(row) != size for row in self.confusion_matrix
        ):
            raise ValueError("Invalid confusion matrix shape.")
        if sum(map(sum, self.confusion_matrix)) != self.sample_count:
            raise ValueError("Confusion matrix count mismatch.")
        correct = sum(row[i] for i, row in enumerate(self.confusion_matrix))
        if not math.isclose(self.accuracy, correct / self.sample_count):
            raise ValueError("Scene accuracy does not match confusion matrix.")
        return self


class PredictionReport(StrictRecord):
    dataset: Literal["AADB"]
    manifest_sha256: Sha256
    asset_count: int = Field(gt=0)
    database: Literal["visual_asset_intelligence_evaluation"]
    model_name: Literal["scene-aware-vit"]
    model_version: LegacyVersion
    overall: Regression
    attributes: dict[str, Regression]
    mean_attribute_srcc: Correlation | None
    valid_attribute_srcc_count: int = Field(ge=0, le=len(ATTRIBUTES))
    scene_coverage: Fraction
    scene_classification: SceneMetrics

    @model_validator(mode="after")
    def verify_aggregates(self):
        if set(self.attributes) != set(ATTRIBUTES):
            raise ValueError("Unexpected attribute inventory.")
        for row in (self.overall, *self.attributes.values()):
            if row.sample_count != self.asset_count:
                raise ValueError("Regression sample count mismatch.")
            if row.rmse + 1e-12 < row.mae or row.mae + 1e-12 < abs(row.bias):
                raise ValueError("Inconsistent regression errors.")
        valid = [row.srcc for row in self.attributes.values() if row.srcc is not None]
        if len(valid) != self.valid_attribute_srcc_count:
            raise ValueError("Attribute correlation count mismatch.")
        expected = sum(valid) / len(valid) if valid else None
        actual = self.mean_attribute_srcc
        if (expected is None) != (actual is None) or (
            expected is not None
            and actual is not None
            and not math.isclose(expected, actual, abs_tol=1e-12)
        ):
            raise ValueError("Mean attribute correlation mismatch.")
        count = self.scene_classification.sample_count
        if count > self.asset_count or not math.isclose(
            self.scene_coverage, count / self.asset_count
        ):
            raise ValueError("Scene coverage inconsistent with counts.")
        return self


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def canonical_digest(value: dict) -> str:
    raw = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def prepare_evidence(
    report_path: Path, manifest_path: Path, root: Path, record: ModelRecord
) -> dict:
    """Verify local references and aggregate consistency; never perform inference."""
    with report_path.open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError("Prediction report exceeds size limit.")
    parsed = json.loads(
        raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
    )
    report = PredictionReport.model_validate(parsed)
    record = ModelRecord.model_validate_json(record.model_dump_json(), strict=True)
    if (
        report.model_version != record.model_version
        or report.model_name != record.descriptor.model_name
    ):
        raise ValueError("Prediction report does not match the registered checkpoint.")
    manifest = verify_manifest(manifest_path, root)
    if manifest["manifest_sha256"] != report.manifest_sha256:
        raise ValueError("Prediction report does not match the manifest.")
    if manifest["split"] != "test":
        raise ValueError("Expected AADB test manifest.")
    samples = manifest["samples"]
    labeled = [row for row in samples if row["reference_scene_label"] is not None]
    if len(samples) != report.asset_count or (
        len(labeled) != report.scene_classification.sample_count
    ):
        raise ValueError("Report counts do not match the verified manifest.")
    scene_counts = {
        label: sum(row["reference_scene_label"] == label for row in labeled)
        for label in SCENE_LABELS
    }
    for i, label in enumerate(SCENE_LABELS):
        if sum(report.scene_classification.confusion_matrix[i]) != scene_counts[label]:
            raise ValueError("Confusion matrix support does not match references.")

    metrics = {}
    for prefix, row in [
        ("overall", report.overall),
        *((f"attribute.{name}", report.attributes[name]) for name in ATTRIBUTES),
    ]:
        for name in ("srcc", "plcc", "mae", "rmse", "bias"):
            value = getattr(row, name)
            if value is not None:
                metrics[f"{prefix}.{name}"] = value
    if report.mean_attribute_srcc is not None:
        metrics["mean_attribute_srcc"] = report.mean_attribute_srcc
    for name in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
        metrics[f"scene.{name}"] = getattr(report.scene_classification, name)
    metrics["scene.coverage"] = report.scene_coverage
    metrics["asset_count"] = report.asset_count
    metrics["scene.sample_count"] = len(labeled)
    metrics["valid_attribute_srcc_count"] = report.valid_attribute_srcc_count
    evidence = {
        "schema_version": 1,
        "evaluation_type": "stored_prediction_metrics",
        "pipeline_provenance": "retrospective_checkpoint_match",
        "dataset": "AADB",
        "split": "test",
        "manifest_sha256": report.manifest_sha256,
        "source_report_sha256": hashlib.sha256(raw).hexdigest(),
        "model_version": record.model_version,
        "registry_pipeline_version": record.pipeline_version,
        "metrics": metrics,
        "registry_reference": record.model_dump(mode="json"),
        "scene_confusion_matrix": report.scene_classification.confusion_matrix,
        "scene_labels": list(SCENE_LABELS),
        "undefined_correlations_omitted": True,
    }
    # Stable identity excludes file locations and tracking environment.
    evidence["evidence_sha256"] = canonical_digest(evidence)
    return evidence


def verify_reproduction(first: dict, second: dict) -> None:
    """Compare independently computed aggregates; raw report bytes may differ."""
    for key in (
        "manifest_sha256",
        "model_version",
        "registry_pipeline_version",
        "scene_confusion_matrix",
        "scene_labels",
    ):
        if first[key] != second[key]:
            raise ValueError(f"Reproduction reference mismatch: {key}")
    a, b = first["metrics"], second["metrics"]
    if set(a) != set(b):
        raise ValueError("Reproduction metric inventory mismatch.")
    for key in a:
        if not math.isclose(a[key], b[key], rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"Reproduction metric mismatch: {key}")
