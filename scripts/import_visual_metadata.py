"""Import validated VLM test-pilot evidence into the dedicated evaluation database."""

import argparse
import json
from pathlib import Path

from visual_asset_intelligence.datasets.manifest import verify_manifest
from visual_asset_intelligence.generation.metadata_import import validate_report

EVALUATION_DATABASE = "visual_asset_intelligence_evaluation"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    manifest = verify_manifest(args.manifest, Path("."))
    batch = validate_report(
        json.loads(args.report.read_text(encoding="utf-8")), manifest
    )
    print(f"Validated generated metadata: {len(batch.records)} assets")
    if args.validate_only:
        print("VALIDATION PASSED (NO DATABASE WRITES)")
        return

    from sqlalchemy import text

    from visual_asset_intelligence.database.repositories.visual_metadata_repository import (  # noqa: E501
        VisualMetadataRepository,
    )
    from visual_asset_intelligence.database.session import create_session

    with create_session() as session, session.begin():
        database = session.execute(text("SELECT current_database()")).scalar_one()
        if database != EVALUATION_DATABASE:
            raise RuntimeError("Refusing import outside the dedicated evaluation DB.")
        result = VisualMetadataRepository(session).save_batch(batch)
    print(f"Database: {database}")
    print(json.dumps(result, indent=2))
    print("VISUAL METADATA IMPORT PASSED")


if __name__ == "__main__":
    main()
