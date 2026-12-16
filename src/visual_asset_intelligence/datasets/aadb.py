"""Reproducible AADB dataset selection and provenance tracking."""

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

SPLIT_FILES = {
    "train": "train_scene_filled.csv",
    "validation": "val_with_scene.csv",
    "test": "test_with_scene.csv",
}

ATTRIBUTES = (
    "BalancingElements",
    "ColorHarmony",
    "Content",
    "DoF",
    "Light",
    "MotionBlur",
    "Object",
    "Repetition",
    "RuleOfThirds",
    "Symmetry",
    "VividColor",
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

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    """Calculate a file content fingerprint."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    """Read CSV annotations without modifying the source."""
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def parse_scene(value: str | None) -> int | None:
    """Parse an optional numeric scene label."""
    if value is None:
        return None

    value = value.strip()

    if not value or value.lower() == "nan":
        return None

    number = float(value)

    if (
        not math.isfinite(number)
        or not number.is_integer()
        or not 0 <= number < len(SCENE_LABELS)
    ):
        raise ValueError(f"Invalid scene ID: {value}")

    return int(number)


def parse_score(
    value: str,
    *,
    lower: float = 0.0,
    upper: float = 1.0,
) -> float:
    """Validate a finite annotation score."""
    number = float(value)

    if not math.isfinite(number) or not lower <= number <= upper:
        raise ValueError(f"Score outside [{lower}, {upper}]: {value}")

    return number


def load_splits(annotation_dir: Path) -> dict:
    """Load and validate annotation splits."""
    splits = {}

    required = {
        "ImageFile",
        "score",
        "scene",
        *ATTRIBUTES,
    }

    for split, filename in SPLIT_FILES.items():
        rows = read_csv(annotation_dir / filename)

        if not rows:
            raise ValueError(f"Empty split: {split}")

        names = set()

        for row in rows:
            if not required.issubset(row):
                raise ValueError(f"Missing columns in {filename}")

            name = row["ImageFile"].strip()

            if not name or Path(name).name != name:
                raise ValueError(f"Invalid image filename: {name}")

            if name in names:
                raise ValueError(f"Duplicate image in {split}: {name}")

            names.add(name)
            row["ImageFile"] = name

            parse_scene(row["scene"])
            parse_score(row["score"])

            for attribute in ATTRIBUTES:
                lower = 0.0 if attribute in {"Repetition", "Symmetry"} else -1.0

                parse_score(
                    row[attribute],
                    lower=lower,
                )

        splits[split] = rows

    return splits


def load_provenance(
    annotation_dir: Path,
) -> tuple[dict, set]:
    """Load CADB matching provenance."""
    matches = {}

    for row in read_csv(annotation_dir / "matches.csv"):
        name = row["AADB_image"].strip()

        if not name or name in matches:
            raise ValueError(f"Invalid or duplicate match: {name}")

        distance = int(row["hamming_distance"])

        if distance < 0:
            raise ValueError("Negative Hamming distance")

        cadb_image = row["CADB_image"].strip()

        if not cadb_image:
            raise ValueError("Missing CADB filename")

        matches[name] = {
            "cadb_image": cadb_image,
            "hamming_distance": distance,
        }

    missed = set()

    for row in read_csv(annotation_dir / "missed_aadb.csv"):
        name = row["AADB_image_not_in_CADB"].strip()

        if not name or name in missed:
            raise ValueError(f"Invalid or duplicate unmatched image: {name}")

        missed.add(name)

    if set(matches) & missed:
        raise ValueError("Matched and unmatched sets overlap.")

    return matches, missed


def build_image_inventory(image_dir: Path) -> dict:
    """Map unique filenames to physical image paths."""
    inventory = {}

    for path in sorted(image_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        if path.name in inventory:
            raise ValueError(f"Duplicate image filename: {path.name}")

        inventory[path.name] = path

    return inventory


def select_rows(
    splits: dict,
    *,
    split: str,
    limit: int | None = None,
    seed: int = 42,
    scene: str | None = None,
    exclude_overlap: bool = True,
    require_scene: bool = False,
    eligible_filenames: set[str] | None = None,
    sampling: str = "random",
) -> list[dict]:
    """Select a deterministic subset of annotations."""
    if split not in splits:
        raise ValueError(f"Unknown split: {split}")

    if limit is not None and limit <= 0:
        raise ValueError("Limit must be positive.")

    if scene is not None and scene not in SCENE_LABELS:
        raise ValueError(f"Unknown scene: {scene}")

    if sampling not in {"random", "stratified"}:
        raise ValueError(f"Unknown sampling method: {sampling}")
    excluded_names = set()

    if exclude_overlap:
        for other_split, rows in splits.items():
            if other_split != split:
                excluded_names.update(row["ImageFile"] for row in rows)

    candidates = []

    for row in splits[split]:
        if (
            eligible_filenames is not None
            and row["ImageFile"] not in eligible_filenames
        ):
            continue

        if row["ImageFile"] in excluded_names:
            continue

        scene_id = parse_scene(row["scene"])

        if require_scene and scene_id is None:
            continue

        if scene is not None:
            if scene_id is None:
                continue

            if SCENE_LABELS[scene_id] != scene:
                continue

        candidates.append(row)

    candidates.sort(key=lambda row: row["ImageFile"])

    if not candidates:
        raise ValueError("No images satisfy the selection criteria.")

    if limit is not None:
        if limit > len(candidates):
            raise ValueError(
                f"Requested {limit} images, but only {len(candidates)} are eligible."
            )

        if sampling == "stratified":
            candidates = stratified_sample(
                candidates,
                limit=limit,
                seed=seed,
            )
        else:
            candidates = random.Random(seed).sample(
                candidates,
                limit,
            )

    return sorted(
        candidates,
        key=lambda row: row["ImageFile"],
    )


def build_manifest(
    *,
    project_root: Path,
    split: str,
    limit: int | None = None,
    seed: int = 42,
    scene: str | None = None,
    exclude_overlap: bool = True,
    require_scene: bool = False,
    integrity_report: Path | None = None,
    sampling: str = "random",
) -> dict:
    """Create a content-addressed dataset manifest."""
    root = project_root.resolve()

    annotation_dir = root / "data/annotations"
    image_dir = root / "data/raw/images"

    splits = load_splits(annotation_dir)

    matches, missed = load_provenance(annotation_dir)

    inventory = build_image_inventory(image_dir)

    provenance_names = set(matches) | missed

    if provenance_names != set(inventory):
        raise ValueError("Image inventory and provenance files differ.")
    eligible_filenames = None

    if integrity_report is not None:
        if not exclude_overlap:
            raise ValueError("Integrity audit requires split overlap exclusion.")

        eligible_filenames = load_content_safe_filenames(
            integrity_report,
            split=split,
        )

    rows = select_rows(
        splits,
        split=split,
        limit=limit,
        seed=seed,
        scene=scene,
        exclude_overlap=exclude_overlap,
        require_scene=require_scene,
        eligible_filenames=eligible_filenames,
        sampling=sampling,
    )

    samples = []
    seen_hashes = set()

    for row in rows:
        filename = row["ImageFile"]

        if filename not in inventory:
            raise FileNotFoundError(filename)

        path = inventory[filename].resolve()

        scene_id = parse_scene(row["scene"])

        match = matches.get(filename)

        if scene_id is None:
            source = "missing"
        elif match is not None:
            source = "cadb_match"
        elif filename in missed and split == "train":
            source = "classifier"
        else:
            source = "unknown"

        asset_id = sha256_file(path)

        if asset_id in seen_hashes:
            raise ValueError(f"Duplicate image content: {filename}")

        seen_hashes.add(asset_id)

        attributes = {}

        for attribute in ATTRIBUTES:
            lower = 0.0 if attribute in {"Repetition", "Symmetry"} else -1.0

            attributes[attribute] = parse_score(
                row[attribute],
                lower=lower,
            )

        samples.append(
            {
                "asset_id": asset_id,
                "filename": filename,
                "relative_path": path.relative_to(root).as_posix(),
                "split": split,
                "ground_truth_score": parse_score(row["score"]),
                "attributes": attributes,
                "reference_scene_id": scene_id,
                "reference_scene_label": (
                    SCENE_LABELS[scene_id] if scene_id is not None else None
                ),
                "scene_label_source": source,
                "cadb_image": (match["cadb_image"] if match is not None else None),
                "hamming_distance": (
                    match["hamming_distance"] if match is not None else None
                ),
            }
        )

    source_files = [
        *SPLIT_FILES.values(),
        "matches.csv",
        "missed_aadb.csv",
    ]
    if integrity_report is not None:
        verify_audit_fingerprints(
            integrity_report,
            samples,
        )
    return {
        "dataset_name": "AADB",
        "manifest_version": "1.0",
        "split": split,
        "seed": seed,
        "requested_limit": limit,
        "sample_size": len(samples),
        "scene_filter": scene,
        "require_scene": require_scene,
        "exclude_split_overlap": exclude_overlap,
        "source_annotation": SPLIT_FILES[split],
        "source_fingerprints": {
            filename: sha256_file(annotation_dir / filename)
            for filename in source_files
        },
        "samples": samples,
        "sampling_method": sampling,
        "content_overlap_excluded": integrity_report is not None,
        "integrity_report_sha256": (
            sha256_file(integrity_report) if integrity_report is not None else None
        ),
    }


def load_content_safe_filenames(
    report_path: Path,
    *,
    split: str,
) -> set[str]:
    """Load eligible test filenames from an integrity audit."""
    if split != "test":
        raise ValueError("Content-safe audit selection currently supports test only.")

    report = json.loads(report_path.read_text(encoding="utf-8"))

    filenames = report["clean_test_filenames"]

    if len(filenames) != len(set(filenames)):
        raise ValueError("Duplicate filenames in integrity audit.")

    if len(filenames) != report["clean_test_image_count"]:
        raise ValueError("Inconsistent integrity audit sample count.")

    return set(filenames)


def stratified_sample(
    rows: list[dict],
    *,
    limit: int,
    seed: int = 42,
) -> list[dict]:
    """Sample proportionally across scene groups."""
    if not 1 <= limit <= len(rows):
        raise ValueError("Invalid stratified sample size.")

    groups = defaultdict(list)

    for row in sorted(
        rows,
        key=lambda item: item["ImageFile"],
    ):
        scene_id = parse_scene(row["scene"])

        key = str(scene_id) if scene_id is not None else "missing"

        groups[key].append(row)

    keys = sorted(groups)

    if limit < len(keys):
        raise ValueError("Sample size is smaller than the number of scene groups.")

    allocations = {key: 1 for key in keys}

    ideal = {key: limit * len(groups[key]) / len(rows) for key in keys}

    remaining = limit - len(keys)

    while remaining:
        eligible = [key for key in keys if allocations[key] < len(groups[key])]

        selected = max(
            eligible,
            key=lambda key: ideal[key] - allocations[key],
        )

        allocations[selected] += 1
        remaining -= 1

    rng = random.Random(seed)

    samples = []

    for key in keys:
        samples.extend(
            rng.sample(
                groups[key],
                allocations[key],
            )
        )

    return sorted(
        samples,
        key=lambda row: row["ImageFile"],
    )


def verify_audit_fingerprints(
    report_path: Path,
    samples: list[dict],
) -> None:
    """Check selected images against audited fingerprints."""
    report = json.loads(report_path.read_text(encoding="utf-8"))

    fingerprints = report["image_fingerprints"]

    for sample in samples:
        filename = sample["filename"]

        if fingerprints.get(filename) != sample["asset_id"]:
            raise ValueError(f"Image differs from integrity audit: {filename}")
