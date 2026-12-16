"""Audit AADB dataset integrity and annotation consistency."""

import argparse
import csv
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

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

REQUIRED_COLUMNS = {
    "ImageFile",
    "score",
    "scene",
    *ATTRIBUTES,
}


def audit_dataset(image_dir: Path, annotation_dir: Path) -> dict:
    image_paths = sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    image_counts = Counter(path.name for path in image_paths)
    image_names = set(image_counts)

    duplicate_image_names = sorted(
        name for name, count in image_counts.items() if count > 1
    )

    split_names = {}
    split_reports = {}

    for split, filename in SPLIT_FILES.items():
        csv_path = annotation_dir / filename

        with csv_path.open(
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames or [])

            if missing_columns:
                raise ValueError(
                    f"{filename}: missing columns {sorted(missing_columns)}"
                )

            rows = list(reader)

        names = [row["ImageFile"].strip() for row in rows]
        counts = Counter(names)
        unique_names = set(names)

        split_names[split] = unique_names

        duplicate_rows = sorted(name for name, count in counts.items() if count > 1)

        missing_images = sorted(unique_names - image_names)

        missing_scenes = 0
        invalid_scenes = []
        invalid_annotations = []
        scene_distribution = Counter()

        numeric_columns = ("score", *ATTRIBUTES)

        ranges = {column: [math.inf, -math.inf] for column in numeric_columns}

        for row in rows:
            name = row["ImageFile"].strip()
            scene = row["scene"].strip()

            if not scene or scene.lower() == "nan":
                missing_scenes += 1
            else:
                try:
                    value = float(scene)

                    if (
                        not math.isfinite(value)
                        or not value.is_integer()
                        or not 0 <= value <= 9
                    ):
                        raise ValueError("Invalid scene")

                    scene_distribution[int(value)] += 1

                except ValueError:
                    invalid_scenes.append(name)

            for column in numeric_columns:
                try:
                    value = float(row[column])

                    if not math.isfinite(value):
                        raise ValueError("Non-finite value")

                    lower = (
                        0.0 if column in {"score", "Repetition", "Symmetry"} else -1.0
                    )

                    if not lower <= value <= 1.0:
                        invalid_annotations.append(
                            {
                                "image": name,
                                "column": column,
                                "value": value,
                            }
                        )

                    ranges[column][0] = min(ranges[column][0], value)
                    ranges[column][1] = max(ranges[column][1], value)

                except (ValueError, TypeError):
                    invalid_annotations.append(
                        {
                            "image": name,
                            "column": column,
                            "value": row[column],
                        }
                    )

        observed_ranges = {
            column: {
                "min": bounds[0] if math.isfinite(bounds[0]) else None,
                "max": bounds[1] if math.isfinite(bounds[1]) else None,
            }
            for column, bounds in ranges.items()
        }

        split_reports[split] = {
            "annotation_file": filename,
            "rows": len(rows),
            "unique_images": len(unique_names),
            "duplicate_rows": duplicate_rows,
            "missing_images": missing_images,
            "missing_scenes": missing_scenes,
            "invalid_scenes": invalid_scenes,
            "invalid_annotations": invalid_annotations,
            "scene_distribution": dict(sorted(scene_distribution.items())),
            "observed_ranges": observed_ranges,
        }

    overlaps = {
        f"{first}_{second}": sorted(split_names[first] & split_names[second])
        for first, second in combinations(split_names, 2)
    }

    annotated_images = set().union(*split_names.values())

    passed = (
        bool(image_paths)
        and not duplicate_image_names
        and not any(overlaps.values())
        and all(
            report["rows"] > 0
            and not report["duplicate_rows"]
            and not report["missing_images"]
            and not report["invalid_scenes"]
            and not report["invalid_annotations"]
            for report in split_reports.values()
        )
    )

    return {
        "passed": passed,
        "total_image_files": len(image_paths),
        "unique_image_names": len(image_names),
        "total_annotation_rows": sum(
            report["rows"] for report in split_reports.values()
        ),
        "unique_annotated_images": len(annotated_images),
        "duplicate_image_names": duplicate_image_names,
        "unannotated_images": sorted(image_names - annotated_images),
        "split_overlaps": overlaps,
        "splits": split_reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit AADB dataset integrity.")

    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data/raw/images"),
    )

    parser.add_argument(
        "--annotation-dir",
        type=Path,
        default=Path("data/annotations"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/dataset_audit.json"),
    )

    args = parser.parse_args()

    report = audit_dataset(
        args.image_dir,
        args.annotation_dir,
    )

    print("=" * 70)
    print("AADB DATASET INTEGRITY AUDIT")
    print("=" * 70)

    print("Image files:", report["total_image_files"])
    print("Annotation rows:", report["total_annotation_rows"])
    print("Unique annotated images:", report["unique_annotated_images"])
    print("Duplicate filenames:", len(report["duplicate_image_names"]))
    print("Unannotated images:", len(report["unannotated_images"]))

    for split, result in report["splits"].items():
        print(f"\n{split.upper()}")
        print("-" * 40)

        print("Rows:", result["rows"])
        print("Unique images:", result["unique_images"])
        print("Duplicate rows:", len(result["duplicate_rows"]))
        print("Missing images:", len(result["missing_images"]))
        print("Missing scenes:", result["missing_scenes"])
        print("Invalid scenes:", len(result["invalid_scenes"]))
        print(
            "Invalid annotations:",
            len(result["invalid_annotations"]),
        )

        print("\nScene distribution:")

        for scene, count in result["scene_distribution"].items():
            print(f"  Scene {scene}: {count}")

        print("\nObserved annotation ranges:")

        for column, bounds in result["observed_ranges"].items():
            print(f"  {column:20s}: {bounds['min']} to {bounds['max']}")

    print("\nSPLIT OVERLAPS")

    for name, overlap in report["split_overlaps"].items():
        print(f"{name}: {len(overlap)}")

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nAudit status:", "PASSED" if report["passed"] else "FAILED")
    print("Report saved to:", args.output)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
