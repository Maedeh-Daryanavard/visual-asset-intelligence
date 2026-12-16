"""Prepare reproducible AADB dataset manifests."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from visual_asset_intelligence.datasets.aadb import (
    SCENE_LABELS,
    SPLIT_FILES,
    build_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare an AADB dataset manifest.")

    parser.add_argument(
        "--split",
        choices=tuple(SPLIT_FILES),
        required=True,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--scene",
        choices=SCENE_LABELS,
        default=None,
    )

    parser.add_argument(
        "--require-scene",
        action="store_true",
    )

    parser.add_argument(
        "--allow-overlap",
        action="store_true",
        help="Allow images shared with other splits.",
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--sampling",
        choices=("random", "stratified"),
        default="random",
    )

    parser.add_argument(
        "--integrity-report",
        type=Path,
        default=None,
        help="Use exact-content-safe images from an integrity audit.",
    )
    args = parser.parse_args()

    try:
        manifest = build_manifest(
            project_root=args.project_root,
            split=args.split,
            limit=args.limit,
            seed=args.seed,
            scene=args.scene,
            exclude_overlap=not args.allow_overlap,
            require_scene=args.require_scene,
            sampling=args.sampling,
            integrity_report=args.integrity_report,
        )

    except (ValueError, OSError, KeyError) as error:
        parser.exit(
            1,
            f"Dataset preparation failed: {error}\n",
        )

    canonical = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    manifest["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    samples = manifest["samples"]

    provenance = Counter(sample["scene_label_source"] for sample in samples)

    scenes = Counter(sample["reference_scene_label"] or "missing" for sample in samples)

    print("=" * 70)
    print("AADB DATASET MANIFEST")
    print("=" * 70)

    print("Split:", manifest["split"])
    print("Selected images:", len(samples))
    print("Seed:", manifest["seed"])
    print(
        "Exclude split overlap:",
        manifest["exclude_split_overlap"],
    )

    print("\nScene label provenance:")

    for name, count in sorted(provenance.items()):
        print(f"  {name}: {count}")

    print("\nScene distribution:")

    for name, count in sorted(scenes.items()):
        print(f"  {name}: {count}")

    print(
        "\nManifest SHA-256:",
        manifest["manifest_sha256"],
    )

    print("Manifest saved to:", args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
