"""Audit image integrity and exact content leakage."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

from PIL import Image

from visual_asset_intelligence.datasets.aadb import (
    build_image_inventory,
    load_splits,
    sha256_file,
)


def audit_image_integrity(project_root: Path) -> dict:
    """Check image decoding and cross-split content overlap."""
    started = perf_counter()

    inventory = build_image_inventory(project_root / "data/raw/images")

    splits = load_splits(project_root / "data/annotations")

    hashes = {}
    hash_groups = defaultdict(list)
    invalid_images = []

    for index, (filename, path) in enumerate(
        inventory.items(),
        start=1,
    ):
        try:
            with Image.open(path) as image:
                image.verify()

            with Image.open(path) as image:
                image.load()

            asset_id = sha256_file(path)

            hashes[filename] = asset_id
            hash_groups[asset_id].append(filename)

        except (OSError, ValueError, Image.DecompressionBombError) as error:
            invalid_images.append(
                {
                    "filename": filename,
                    "error": str(error),
                }
            )

        if index % 500 == 0:
            print(f"Checked {index}/{len(inventory)} images")

    duplicate_content = [
        {
            "asset_id": asset_id,
            "filenames": names,
        }
        for asset_id, names in hash_groups.items()
        if len(names) > 1
    ]

    split_hashes = {}

    for split, rows in splits.items():
        split_hashes[split] = {
            hashes[row["ImageFile"]] for row in rows if row["ImageFile"] in hashes
        }

    overlaps = {}

    for first, second in combinations(split_hashes, 2):
        common = split_hashes[first] & split_hashes[second]

        overlaps[f"{first}_{second}"] = [
            {
                "asset_id": asset_id,
                "filenames": hash_groups[asset_id],
            }
            for asset_id in sorted(common)
        ]

    train_validation_hashes = split_hashes["train"] | split_hashes["validation"]

    clean_test = [
        row["ImageFile"]
        for row in splits["test"]
        if row["ImageFile"] in hashes
        and hashes[row["ImageFile"]] not in train_validation_hashes
    ]

    clean_test_hashes = {hashes[name] for name in clean_test}

    return {
        "total_images": len(inventory),
        "valid_images": len(hashes),
        "invalid_images": invalid_images,
        "unique_content_hashes": len(hash_groups),
        "duplicate_content_groups": duplicate_content,
        "cross_split_content_overlaps": overlaps,
        "clean_test_image_count": len(clean_test),
        "clean_test_unique_content_count": len(clean_test_hashes),
        "clean_test_filenames": sorted(clean_test),
        "elapsed_seconds": perf_counter() - started,
        "image_fingerprints": hashes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit image content integrity.")

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/image_integrity_audit.json"),
    )

    args = parser.parse_args()

    report = audit_image_integrity(args.project_root.resolve())

    print("\n" + "=" * 70)
    print("IMAGE INTEGRITY AUDIT")
    print("=" * 70)

    print("Total images:", report["total_images"])
    print("Valid images:", report["valid_images"])
    print(
        "Invalid images:",
        len(report["invalid_images"]),
    )

    print(
        "Unique content hashes:",
        report["unique_content_hashes"],
    )

    print(
        "Duplicate content groups:",
        len(report["duplicate_content_groups"]),
    )

    print("\nCross-split content overlaps:")

    for name, items in report["cross_split_content_overlaps"].items():
        print(f"  {name}: {len(items)}")

    print(
        "\nContent-safe test images:",
        report["clean_test_image_count"],
    )

    print(
        "Unique content-safe test images:",
        report["clean_test_unique_content_count"],
    )

    print(f"Elapsed: {report['elapsed_seconds']:.2f} seconds")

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

    print("Report saved to:", args.output)

    return 1 if report["invalid_images"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
