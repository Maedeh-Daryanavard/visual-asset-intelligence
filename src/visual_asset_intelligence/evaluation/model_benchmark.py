"""Reproducible, paired IAQA benchmark evidence and aggregate replay."""

import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS
from visual_asset_intelligence.datasets.manifest import calculate_manifest_hash
from visual_asset_intelligence.evaluation.aesthetic_metrics import (
    calculate_regression_metrics,
)
from visual_asset_intelligence.evaluation.context_metrics import calculate_scene_metrics
from visual_asset_intelligence.evaluation.ground_truth import (
    GroundTruthDataset,
    load_ground_truth,
    validate_score,
)
from visual_asset_intelligence.evaluation.performance_metrics import (
    calculate_performance_metrics,
)
from visual_asset_intelligence.mlops.evidence import canonical_digest
from visual_asset_intelligence.mlops.registry import ModelRecord, Sha256, StrictRecord
from visual_asset_intelligence.recommendation.attribute_normalization import (
    ATTRIBUTE_RANGES,
)

PROTOCOL = "paired-aadb-cpu-v1"
MODEL_NAMES = {"teacher": "scene-aware-vit", "student": "scene-aware-hybrid-snn"}
MAX_REPORT_BYTES = 16 * 1024 * 1024
Finite = Annotated[float, Field(allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class BenchmarkRow(StrictRecord):
    asset_id: Sha256
    scene_label: str
    scene_index: int = Field(ge=0, lt=len(SCENE_LABELS))
    scene_confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    overall_score: Finite
    attributes: dict[str, Finite]
    decode_ms: Nonnegative
    scene_ms: Nonnegative
    aesthetic_ms: Positive
    pipeline_ms: Positive

    @model_validator(mode="after")
    def check_row(self):
        if SCENE_LABELS[self.scene_index] != self.scene_label:
            raise ValueError("Invalid scene label/index pair.")
        if set(self.attributes) != set(ATTRIBUTES):
            raise ValueError("Invalid prediction attribute inventory.")
        for name, value in self.attributes.items():
            validate_score(value, *ATTRIBUTE_RANGES[name], name)
        total = self.decode_ms + self.scene_ms + self.aesthetic_ms
        if not math.isclose(self.pipeline_ms, total, abs_tol=1e-6, rel_tol=1e-9):
            raise ValueError("Pipeline timing does not match component timings.")
        return self


class MemoryEvidence(StrictRecord):
    baseline_rss_mib: Positive
    peak_load_warmup_and_run_rss_mib: Positive
    peak_measured_rss_mib: Positive
    sample_interval_ms: Positive

    @model_validator(mode="after")
    def check_peaks(self):
        if self.peak_load_warmup_and_run_rss_mib < max(
            self.baseline_rss_mib, self.peak_measured_rss_mib
        ):
            raise ValueError("Inconsistent sampled RSS maxima.")
        return self


class ModelBenchmarkRun(StrictRecord):
    schema_version: Literal[1] = 1
    protocol: Literal["paired-aadb-cpu-v1"] = PROTOCOL
    dataset: Literal["AADB"] = "AADB"
    split: Literal["test"] = "test"
    model: Literal["teacher", "student"]
    registry: ModelRecord
    manifest_sha256: Sha256
    benchmark_code_sha256: Sha256
    manifest_count: int = Field(gt=0)
    selection_seed: int
    sample_limit: int | None = Field(default=None, gt=0)
    warmup_count: int = Field(gt=0)
    threads: int = Field(gt=0)
    interop_threads: Literal[1] = 1
    device: Literal["cpu"] = "cpu"
    runtime: dict[str, str]
    aesthetic_parameters: int = Field(gt=0)
    scene_parameters: int = Field(gt=0)
    image_size: int = Field(gt=0)
    tta_views: int = Field(ge=1, le=2)
    time_steps: int | None = Field(default=None, gt=0)
    model_load_ms: Positive
    memory: MemoryEvidence
    elapsed_seconds: Positive
    records: list[BenchmarkRow] = Field(min_length=1)

    @model_validator(mode="after")
    def check_run(self):
        if self.registry.descriptor.model_name != MODEL_NAMES[self.model]:
            raise ValueError("Registry model does not match selection.")
        count = self.sample_limit or self.manifest_count
        if count > self.manifest_count or len(self.records) != count:
            raise ValueError("Benchmark sample count mismatch.")
        if not 1 <= self.warmup_count <= count:
            raise ValueError("Invalid warm-up count.")
        ids = [row.asset_id for row in self.records]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate benchmark asset.")
        if self.model == "student":
            desc = self.registry.descriptor
            if (
                self.aesthetic_parameters != desc.deployment_parameters
                or self.image_size != desc.student_image_size
                or self.tta_views != desc.tta_views
                or self.time_steps != desc.time_steps
            ):
                raise ValueError("Student deployment configuration mismatch.")
        elif self.time_steps is not None:
            raise ValueError("Teacher does not have spiking time steps.")
        if sum(row.pipeline_ms for row in self.records) > (
            self.elapsed_seconds * 1000 + 1e-6
        ):
            raise ValueError("Measured wall time is shorter than pipeline times.")
        if not self.runtime:
            raise ValueError("Missing runtime metadata.")
        return self


def select_samples(manifest, seed, limit=None):
    if manifest.get("dataset_name") != "AADB" or manifest["split"] != "test":
        raise ValueError("The benchmark requires the AADB test manifest.")
    samples = sorted(manifest["samples"], key=lambda row: row["asset_id"])
    if limit is not None and not 1 <= limit <= len(samples):
        raise ValueError("Sample limit outside manifest bounds.")
    random.Random(seed).shuffle(samples)
    return samples if limit is None else samples[:limit]


def verified_selection(manifest_path, root, seed, limit=None):
    """Use the existing checked references; preserve the verified manifest identity."""
    dataset = load_ground_truth(manifest_path, root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        calculate_manifest_hash(manifest) != dataset.manifest_sha256
        or manifest["manifest_sha256"] != dataset.manifest_sha256
    ):
        raise ValueError("Manifest changed during verification.")
    return dataset, select_samples(manifest, seed, limit)


def envelope(run: ModelBenchmarkRun) -> dict:
    data = run.model_dump(mode="json")
    return {"run": data, "evidence_sha256": canonical_digest(data)}


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate evidence key: {key}")
        result[key] = value
    return result


def read_run(path: Path) -> ModelBenchmarkRun:
    with path.open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError("Benchmark report exceeds the size limit.")
    parsed = json.loads(raw, object_pairs_hook=_unique_pairs)
    if not isinstance(parsed, dict) or set(parsed) != {"run", "evidence_sha256"}:
        raise ValueError("Invalid benchmark report wrapper.")
    if canonical_digest(parsed["run"]) != parsed["evidence_sha256"]:
        raise ValueError("Benchmark evidence fingerprint mismatch.")
    return ModelBenchmarkRun.model_validate_json(
        json.dumps(parsed["run"], allow_nan=False), strict=True
    )


def validate_pair(teacher, student, dataset, samples):
    if (teacher.model, student.model) != ("teacher", "student"):
        raise ValueError("Expected Teacher and Student reports in that order.")
    for field in (
        "manifest_sha256",
        "manifest_count",
        "benchmark_code_sha256",
        "selection_seed",
        "sample_limit",
        "warmup_count",
        "threads",
        "interop_threads",
        "runtime",
        "scene_parameters",
    ):
        if getattr(teacher, field) != getattr(student, field):
            raise ValueError(f"Unmatched benchmark settings: {field}.")
    if teacher.manifest_sha256 != dataset.manifest_sha256:
        raise ValueError("Benchmark manifest identity mismatch.")
    if teacher.manifest_count != len(dataset.records):
        raise ValueError("Reference manifest count mismatch.")
    if teacher.registry.model_version == student.registry.model_version:
        raise ValueError("Expected distinct model checkpoints.")
    if teacher.registry.descriptor.scene_checkpoint != (
        student.registry.descriptor.scene_checkpoint
    ):
        raise ValueError("Scene classifier checkpoints differ.")
    expected_ids = [row["asset_id"] for row in samples]
    if not expected_ids or not set(expected_ids).issubset(dataset.asset_ids):
        raise ValueError("Invalid reference sample selection.")
    for run in (teacher, student):
        if [row.asset_id for row in run.records] != expected_ids:
            raise ValueError("Benchmark asset IDs or order differ.")
    for a, b in zip(teacher.records, student.records, strict=True):
        if (
            a.scene_index != b.scene_index
            or a.scene_label != b.scene_label
            or not math.isclose(
                a.scene_confidence, b.scene_confidence, abs_tol=1e-6, rel_tol=0
            )
        ):
            raise ValueError("Shared scene predictions differ.")


def quality(rows: list[BenchmarkRow], dataset: GroundTruthDataset) -> dict:
    refs = [dataset.records[row.asset_id] for row in rows]
    overall = asdict(
        calculate_regression_metrics(
            [ref.overall_score for ref in refs], [row.overall_score for row in rows]
        )
    )
    attributes = {
        name: asdict(
            calculate_regression_metrics(
                [ref.attributes[name] for ref in refs],
                [row.attributes[name] for row in rows],
            )
        )
        for name in ATTRIBUTES
    }
    valid = [item["srcc"] for item in attributes.values() if item["srcc"] is not None]
    return {
        "overall": overall,
        "attributes": attributes,
        "mean_attribute_srcc": sum(valid) / len(valid) if valid else None,
        "valid_attribute_srcc_count": len(valid),
        "overall_outside_unit_interval": sum(
            not 0 <= row.overall_score <= 1 for row in rows
        ),
    }


def summarize(run: ModelBenchmarkRun, dataset: GroundTruthDataset) -> dict:
    rows = run.records
    by_scene = {}
    for label in (*SCENE_LABELS, "unlabeled"):
        members = [
            row
            for row in rows
            if (dataset.records[row.asset_id].scene_label or "unlabeled") == label
        ]
        if members:
            group = quality(members, dataset)
            by_scene[label] = {
                "count": len(members),
                "overall": group["overall"],
                "mean_attribute_srcc": group["mean_attribute_srcc"],
                "valid_attribute_srcc_count": group["valid_attribute_srcc_count"],
            }
        else:
            by_scene[label] = {"count": 0, "overall": None}
    aesthetic_ms = [row.aesthetic_ms for row in rows]
    return {
        "model_name": run.registry.descriptor.model_name,
        "model_version": run.registry.model_version,
        "pipeline_version": run.registry.pipeline_version,
        "aesthetic_parameters": run.aesthetic_parameters,
        "scene_parameters": run.scene_parameters,
        "checkpoint_bytes": run.registry.descriptor.aesthetic_checkpoint.size_bytes,
        "image_size": run.image_size,
        "tta_views": run.tta_views,
        "time_steps": run.time_steps,
        "model_load_ms": run.model_load_ms,
        "memory": run.memory.model_dump(mode="json"),
        "quality": quality(rows, dataset),
        "per_reference_scene": by_scene,
        "performance": {
            "pipeline": asdict(
                calculate_performance_metrics(
                    [row.pipeline_ms for row in rows], run.elapsed_seconds
                )
            ),
            "aesthetic": asdict(
                calculate_performance_metrics(aesthetic_ms, sum(aesthetic_ms) / 1000)
            ),
            "decode_mean_ms": sum(row.decode_ms for row in rows) / len(rows),
            "scene_mean_ms": sum(row.scene_ms for row in rows) / len(rows),
        },
    }


def _delta(a, b):
    return b - a if a is not None and b is not None else None


def _reduction(teacher, student):
    return 100 * (1 - student / teacher)


def compare_runs(teacher, student, dataset, samples):
    """Recompute all metrics from matched per-image evidence."""
    validate_pair(teacher, student, dataset, samples)
    a, b = summarize(teacher, dataset), summarize(student, dataset)
    qa, qb = a["quality"], b["quality"]
    labeled = [
        row
        for row in teacher.records
        if dataset.records[row.asset_id].scene_label is not None
    ]
    n = len(teacher.records)
    scene = (
        asdict(
            calculate_scene_metrics(
                [dataset.records[row.asset_id].scene_label for row in labeled],
                [row.scene_label for row in labeled],
            )
        )
        if labeled
        else None
    )
    pa, pb = a["performance"], b["performance"]
    return {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "manifest_sha256": dataset.manifest_sha256,
        "sample_count": n,
        "manifest_count": teacher.manifest_count,
        "full_manifest": n == teacher.manifest_count,
        "selection_seed": teacher.selection_seed,
        "threads": teacher.threads,
        "warmup_count": teacher.warmup_count,
        "runtime": teacher.runtime,
        "benchmark_code_sha256": teacher.benchmark_code_sha256,
        "source_evidence": {
            "teacher": envelope(teacher)["evidence_sha256"],
            "student": envelope(student)["evidence_sha256"],
        },
        "teacher": a,
        "student": b,
        "scene_coverage": len(labeled) / n,
        "shared_scene_classification": scene,
        "tradeoff": {
            "overall_student_minus_teacher": {
                key: _delta(qa["overall"][key], qb["overall"][key])
                for key in ("srcc", "plcc", "mae", "rmse", "bias")
            },
            "mean_attribute_srcc_student_minus_teacher": _delta(
                qa["mean_attribute_srcc"], qb["mean_attribute_srcc"]
            ),
            "aesthetic_parameter_reduction_percent": _reduction(
                a["aesthetic_parameters"], b["aesthetic_parameters"]
            ),
            "aesthetic_checkpoint_reduction_percent": _reduction(
                a["checkpoint_bytes"], b["checkpoint_bytes"]
            ),
            "aesthetic_mean_latency_speedup": (
                pa["aesthetic"]["mean_ms"] / pb["aesthetic"]["mean_ms"]
            ),
            "pipeline_mean_latency_speedup": (
                pa["pipeline"]["mean_ms"] / pb["pipeline"]["mean_ms"]
            ),
            "pipeline_mean_latency_reduction_percent": _reduction(
                pa["pipeline"]["mean_ms"], pb["pipeline"]["mean_ms"]
            ),
            "sampled_measured_peak_rss_reduction_percent": _reduction(
                a["memory"]["peak_measured_rss_mib"],
                b["memory"]["peak_measured_rss_mib"],
            ),
        },
    }
