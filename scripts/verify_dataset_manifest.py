"""Verify a dataset manifest before processing."""

import argparse
from pathlib import Path

from visual_asset_intelligence.datasets.manifest import (
    verify_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a dataset manifest.")

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
    )

    args = parser.parse_args()

    try:
        manifest = verify_manifest(
            args.manifest,
            args.project_root,
        )

    except (ValueError, OSError, KeyError) as error:
        parser.exit(
            1,
            f"Manifest verification failed: {error}\n",
        )

    print("Manifest verification: PASSED")
    print("Dataset:", manifest["dataset_name"])
    print("Split:", manifest["split"])
    print("Images:", manifest["sample_size"])
    print("SHA-256:", manifest["manifest_sha256"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
