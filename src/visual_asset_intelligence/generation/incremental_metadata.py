"""Deterministic, bounded and resumable planning of versioned VLM extraction."""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from visual_asset_intelligence.generation.image_input import MAX_IMAGE_BYTES, ImageInput
from visual_asset_intelligence.generation.visual_metadata import select_scene_samples


@dataclass(frozen=True)
class ExtractionPlan:
    """Disjoint cached, scheduled and deferred subsets of the selected scope."""

    cached: tuple[dict, ...]
    scheduled: tuple[dict, ...]
    deferred: tuple[dict, ...]

    @property
    def selected_count(self) -> int:
        return len(self.cached) + len(self.scheduled) + len(self.deferred)


def select_scope(
    manifest: dict,
    *,
    limit: int | None = None,
    per_scene: int | None = None,
    all_assets: bool = False,
    seed: int = 42,
) -> tuple[dict, ...]:
    """Select exactly one stable scope before considering cached evidence."""
    if sum((limit is not None, per_scene is not None, all_assets)) != 1:
        raise ValueError("Select exactly one extraction scope.")
    samples = manifest["samples"]
    if not samples:
        raise ValueError("Empty extraction manifest.")
    if per_scene is not None:
        return tuple(select_scene_samples(manifest, per_scene, seed))
    if limit is not None:
        if type(limit) is not int or not 1 <= limit <= len(samples):
            raise ValueError("Limit must be within the manifest size.")
        return tuple(samples[:limit])
    return tuple(samples)


def build_plan(
    samples: Sequence[dict],
    *,
    catalog_ids: set[str],
    covered_ids: set[str],
    max_new: int,
) -> ExtractionPlan:
    """Refuse missing catalog assets; never silently ingest them."""
    if type(max_new) is not int or max_new < 1:
        raise ValueError("max_new must be positive.")
    ids = {sample["asset_id"] for sample in samples}
    if not samples or len(ids) != len(samples):
        raise ValueError("Scope must contain unique selected assets.")
    if ids - catalog_ids:
        raise ValueError(f"Missing catalog assets: {len(ids - catalog_ids)}")
    if not covered_ids <= ids:
        raise ValueError("Coverage query returned an asset outside the scope.")
    cached = tuple(sample for sample in samples if sample["asset_id"] in covered_ids)
    missing = tuple(
        sample for sample in samples if sample["asset_id"] not in covered_ids
    )
    return ExtractionPlan(cached, missing[:max_new], missing[max_new:])


def read_verified_image(sample: dict, root: Path) -> ImageInput:
    """Recheck bytes immediately before inference, without passing labels to VLM."""
    root = root.resolve()
    image_dir = (root / "data/raw/images").resolve()
    path = (root / sample["relative_path"]).resolve()
    if not path.is_relative_to(image_dir) or path.name != sample["filename"]:
        raise ValueError("Invalid image path in manifest.")
    with path.open("rb") as file:
        data = file.read(MAX_IMAGE_BYTES + 1)
    if hashlib.sha256(data).hexdigest() != sample["asset_id"]:
        raise ValueError("Image bytes changed after manifest validation.")
    return ImageInput(data)


def execute_plan(
    plan: ExtractionPlan,
    process: Callable[[dict], bool],
    outcomes: list[dict],
) -> None:
    """Invoke a commit-owning callback only for scheduled assets.

    The callback must return after its transaction commits. Fail fast without
    discarding earlier committed results; the caller can report partial progress.
    """
    for sample in plan.scheduled:
        item = {"asset_id": sample["asset_id"], "filename": sample["filename"]}
        try:
            inserted = process(sample)
        except (Exception, KeyboardInterrupt) as exc:
            outcomes.append(
                {**item, "status": "failed", "error_type": type(exc).__name__}
            )
            raise
        outcomes.append({**item, "status": "inserted" if inserted else "unchanged"})
