"""Validate dataset manifests and source fingerprints."""

import hashlib
import json
from pathlib import Path

from visual_asset_intelligence.datasets.aadb import (
    sha256_file,
)


def calculate_manifest_hash(manifest: dict) -> str:
    """Calculate the canonical manifest fingerprint."""
    payload = {
        key: value for key, value in manifest.items() if key != "manifest_sha256"
    }

    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_manifest(
    manifest_path: Path,
    project_root: Path,
) -> dict:
    """Verify manifest structure and file fingerprints."""
    root = project_root.resolve()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest["manifest_version"] != "1.0":
        raise ValueError("Unsupported manifest version")

    if calculate_manifest_hash(manifest) != manifest["manifest_sha256"]:
        raise ValueError("Manifest fingerprint mismatch")

    samples = manifest["samples"]

    if len(samples) != manifest["sample_size"]:
        raise ValueError("Invalid manifest sample count")

    if not samples:
        raise ValueError("Empty manifest")

    annotation_dir = (root / "data/annotations").resolve()

    image_dir = (root / "data/raw/images").resolve()

    for filename, expected in manifest["source_fingerprints"].items():
        path = (annotation_dir / filename).resolve()

        if not path.is_relative_to(annotation_dir):
            raise ValueError("Invalid annotation path")

        if sha256_file(path) != expected:
            raise ValueError(f"Annotation fingerprint mismatch: {filename}")

    seen_ids = set()

    for sample in samples:
        asset_id = sample["asset_id"]

        if asset_id in seen_ids:
            raise ValueError(f"Duplicate asset ID: {asset_id}")

        seen_ids.add(asset_id)

        path = (root / sample["relative_path"]).resolve()

        if not path.is_relative_to(image_dir):
            raise ValueError("Invalid image path")

        if path.name != sample["filename"]:
            raise ValueError("Filename mismatch")

        if sample["split"] != manifest["split"]:
            raise ValueError("Split mismatch")

        if sha256_file(path) != asset_id:
            raise ValueError(f"Image fingerprint mismatch: {path.name}")

    return manifest
