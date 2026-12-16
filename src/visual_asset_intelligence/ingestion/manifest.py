"""Ingest images selected by a verified dataset manifest."""

from pathlib import Path

from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.ingestion.pipeline import ingest_image
from visual_asset_intelligence.schemas.image import ImageMetadata


def ingest_manifest(
    manifest_path: Path,
    project_root: Path = Path("."),
) -> list[ImageMetadata]:
    """Ingest exactly the assets listed in a verified manifest."""
    root = project_root.resolve()

    manifest = verify_manifest(manifest_path, root)

    assets = []

    for sample in manifest["samples"]:
        path = root / sample["relative_path"]

        metadata = ingest_image(path)

        if metadata.asset_id != sample["asset_id"]:
            raise ValueError(f"Asset fingerprint mismatch: {path.name}")

        assets.append(metadata)

    if len(assets) != manifest["sample_size"]:
        raise RuntimeError("Manifest ingestion is incomplete.")

    return assets
