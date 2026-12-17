"""Validated reference annotations for evaluation."""

import math
from dataclasses import dataclass
from pathlib import Path

from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.recommendation.attribute_normalization import (
    ATTRIBUTE_RANGES,
)

SCENE_LABELS = (
    "animal",
    "architecture",
    "cityscape",
    "human",
    "indoor",
    "landscape",
    "night",
    "other",
    "plant",
    "static",
)


@dataclass(frozen=True)
class GroundTruthRecord:
    asset_id: str
    filename: str
    overall_score: float
    attributes: dict[str, float]
    scene_label: str | None
    scene_label_source: str


@dataclass(frozen=True)
class GroundTruthDataset:
    manifest_sha256: str
    records: dict[str, GroundTruthRecord]

    @property
    def asset_ids(self) -> set[str]:
        return set(self.records)

    @property
    def scene_labeled_ids(self) -> set[str]:
        return {
            asset_id
            for asset_id, record in self.records.items()
            if record.scene_label is not None
        }

    @property
    def scene_coverage(self) -> float:
        return len(self.scene_labeled_ids) / len(self.records)


def validate_score(
    value: float,
    lower: float,
    upper: float,
    name: str,
) -> float:
    score = float(value)

    if not math.isfinite(score):
        raise ValueError(f"Non-finite score: {name}")

    if not lower <= score <= upper:
        raise ValueError(f"Score outside valid range: {name}")

    return score


def load_ground_truth(
    manifest_path: Path,
    project_root: Path = Path("."),
) -> GroundTruthDataset:
    manifest = verify_manifest(
        manifest_path,
        project_root.resolve(),
    )

    records = {}

    for sample in manifest["samples"]:
        asset_id = sample["asset_id"]

        if asset_id in records:
            raise ValueError(f"Duplicate asset: {asset_id}")

        attributes = sample["attributes"]

        if set(attributes) != set(ATTRIBUTE_RANGES):
            raise ValueError("Invalid reference attribute set")

        validated_attributes = {}

        for name, bounds in ATTRIBUTE_RANGES.items():
            lower, upper = bounds

            validated_attributes[name] = validate_score(
                attributes[name],
                lower,
                upper,
                name,
            )

        scene = sample["reference_scene_label"]

        if scene is not None and scene not in SCENE_LABELS:
            raise ValueError(f"Invalid reference scene: {scene}")

        records[asset_id] = GroundTruthRecord(
            asset_id=asset_id,
            filename=sample["filename"],
            overall_score=validate_score(
                sample["ground_truth_score"],
                0.0,
                1.0,
                "overall_score",
            ),
            attributes=validated_attributes,
            scene_label=scene,
            scene_label_source=sample["scene_label_source"],
        )

    if not records:
        raise ValueError("Empty ground-truth dataset")

    if len(records) != manifest["sample_size"]:
        raise ValueError("Ground-truth sample count mismatch")

    return GroundTruthDataset(
        manifest_sha256=manifest["manifest_sha256"],
        records=records,
    )
