"""Versioned marginal prediction references from replayed paired benchmarks."""

import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS
from visual_asset_intelligence.mlops.evidence import canonical_digest
from visual_asset_intelligence.mlops.registry import (
    LegacyVersion,
    PipelineVersion,
    Sha256,
    StrictRecord,
)
from visual_asset_intelligence.mlops.telemetry import MODEL_NAMES

FEATURES = ("overall_score", *ATTRIBUTES)
MAX_REFERENCE_COUNT = 100_000
MAX_BASELINE_BYTES = 16 * 1024 * 1024
Finite = Annotated[float, Field(allow_inf_nan=False)]


class ModelReference(StrictRecord):
    model: Literal["teacher", "student"]
    model_name: str
    model_version: LegacyVersion
    pipeline_version: PipelineVersion
    evidence_sha256: Sha256
    sample_count: int = Field(ge=1, le=MAX_REFERENCE_COUNT)
    features: dict[str, list[Finite]]
    scene_counts: dict[str, Annotated[int, Field(ge=0)]]

    @model_validator(mode="after")
    def check_reference(self):
        if self.model_name != MODEL_NAMES[self.model]:
            raise ValueError("Reference model identity mismatch.")
        if set(self.features) != set(FEATURES):
            raise ValueError("Reference feature inventory mismatch.")
        for values in self.features.values():
            if len(values) != self.sample_count or values != sorted(values):
                raise ValueError("Expected sorted marginal reference samples.")
        if set(self.scene_counts) != set(SCENE_LABELS):
            raise ValueError("Reference scene inventory mismatch.")
        if sum(self.scene_counts.values()) != self.sample_count:
            raise ValueError("Reference scene count mismatch.")
        return self


class DriftBaseline(StrictRecord):
    schema_version: Literal[1] = 1
    source: Literal["paired-aadb-cpu-v1"] = "paired-aadb-cpu-v1"
    manifest_sha256: Sha256
    benchmark_code_sha256: Sha256
    comparison_sha256: Sha256
    manifest_count: int = Field(ge=1, le=MAX_REFERENCE_COUNT)
    full_manifest: Literal[True] = True
    models: list[ModelReference] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def check_models(self):
        if [item.model for item in self.models] != ["teacher", "student"]:
            raise ValueError("Expected distinct teacher and student references.")
        if len({item.model_version for item in self.models}) != 2:
            raise ValueError("Expected distinct checkpoint versions.")
        if any(item.sample_count != self.manifest_count for item in self.models):
            raise ValueError("Full reference manifest count mismatch.")
        return self

    @property
    def baseline_sha256(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


def build_baseline(teacher, student, dataset, samples, comparison) -> DriftBaseline:
    """Independently replay evidence; never trust a provided aggregate alone."""
    from visual_asset_intelligence.evaluation.benchmark_reporting import (
        replay_comparison,
    )

    replayed = replay_comparison(comparison, teacher, student, dataset, samples)
    if not replayed["full_manifest"]:
        raise ValueError("Drift reference requires a full-manifest benchmark.")
    models = []
    for run in (teacher, student):
        counts = Counter(row.scene_label for row in run.records)
        features = {
            "overall_score": sorted(row.overall_score for row in run.records),
            **{
                name: sorted(row.attributes[name] for row in run.records)
                for name in ATTRIBUTES
            },
        }
        models.append(
            ModelReference(
                model=run.model,
                model_name=run.registry.descriptor.model_name,
                model_version=run.registry.model_version,
                pipeline_version=run.registry.pipeline_version,
                evidence_sha256=replayed["source_evidence"][run.model],
                sample_count=len(run.records),
                features=features,
                scene_counts={name: counts[name] for name in SCENE_LABELS},
            )
        )
    return DriftBaseline(
        manifest_sha256=replayed["manifest_sha256"],
        benchmark_code_sha256=replayed["benchmark_code_sha256"],
        comparison_sha256=replayed["comparison_sha256"],
        manifest_count=replayed["manifest_count"],
        models=models,
    )


def baseline_envelope(baseline: DriftBaseline) -> dict:
    return {
        "baseline": baseline.model_dump(mode="json"),
        "baseline_sha256": baseline.baseline_sha256,
    }


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate baseline JSON key.")
        result[key] = value
    return result


def read_baseline(path: Path) -> DriftBaseline:
    with path.open("rb") as stream:
        raw = stream.read(MAX_BASELINE_BYTES + 1)
    if len(raw) > MAX_BASELINE_BYTES:
        raise ValueError("Drift baseline exceeds the size limit.")
    parsed = json.loads(raw, object_pairs_hook=_unique_pairs)
    if not isinstance(parsed, dict) or set(parsed) != {
        "baseline",
        "baseline_sha256",
    }:
        raise ValueError("Invalid baseline wrapper.")
    if canonical_digest(parsed["baseline"]) != parsed["baseline_sha256"]:
        raise ValueError("Drift baseline fingerprint mismatch.")
    baseline = DriftBaseline.model_validate(parsed["baseline"])
    if baseline.baseline_sha256 != parsed["baseline_sha256"]:
        raise ValueError("Noncanonical baseline model.")
    return baseline


def write_baseline(path: Path, baseline: DriftBaseline) -> None:
    content = json.dumps(baseline_envelope(baseline), indent=2, allow_nan=False)
    if len(content.encode("utf-8")) + 1 > MAX_BASELINE_BYTES:
        raise ValueError("Drift baseline exceeds the size limit.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")
