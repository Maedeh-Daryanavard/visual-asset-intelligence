"""Audit aesthetic prediction coverage and data quality."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import text

from visual_asset_intelligence.database.session import get_engine

EXPECTED_ATTRIBUTES = {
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
}

EXPECTED_SCENES = {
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
}


def fetch_rows(connection, query, parameters=None):
    """Execute a read-only query and return dictionaries."""
    result = connection.execute(
        text(query),
        parameters or {},
    )
    return [dict(row) for row in result.mappings()]


def audit_coverage():
    """Inspect stored aesthetic predictions."""
    engine = get_engine()

    with engine.connect() as connection:
        connection.execute(text("SET TRANSACTION READ ONLY"))

        assets = fetch_rows(
            connection,
            """
            SELECT asset_id, filename
            FROM assets
            ORDER BY filename, asset_id
            """,
        )

        embeddings = fetch_rows(
            connection,
            """
            SELECT
                model_name,
                model_version,
                collection_name,
                vector_dim,
                COUNT(*) AS records,
                COUNT(DISTINCT asset_id) AS unique_assets
            FROM embedding_records
            GROUP BY
                model_name,
                model_version,
                collection_name,
                vector_dim
            ORDER BY collection_name, model_version
            """,
        )

        versions = fetch_rows(
            connection,
            """
            SELECT
                model_name,
                model_version,
                COUNT(*) AS records,
                COUNT(DISTINCT asset_id) AS unique_assets
            FROM aesthetic_predictions
            GROUP BY model_name, model_version
            ORDER BY unique_assets DESC, model_name, model_version
            """,
        )

        predictions = fetch_rows(
            connection,
            """
            SELECT DISTINCT ON (asset_id)
                id,
                asset_id,
                model_name,
                model_version,
                overall_score,
                scene_label,
                scene_class_index,
                scene_confidence,
                inference_time_ms,
                predicted_at
            FROM aesthetic_predictions
            ORDER BY
                asset_id,
                predicted_at DESC,
                id DESC
            """,
        )

        attributes = fetch_rows(
            connection,
            """
            SELECT
                prediction_id,
                attribute_name,
                score
            FROM attribute_predictions
            ORDER BY prediction_id, attribute_name
            """,
        )

    prediction_map = {row["asset_id"]: row for row in predictions}

    attribute_map = {}

    for row in attributes:
        prediction_id = row["prediction_id"]

        attribute_map.setdefault(
            prediction_id,
            {},
        )[row["attribute_name"]] = row["score"]

    missing_predictions = []
    incomplete_predictions = []
    invalid_scenes = []
    complete_predictions = []
    scene_distribution = {}
    selected_predictions = []

    for asset in assets:
        asset_id = asset["asset_id"]
        filename = asset["filename"]

        prediction = prediction_map.get(asset_id)

        if prediction is None:
            missing_predictions.append(asset)
            continue

        prediction_attributes = attribute_map.get(
            prediction["id"],
            {},
        )

        actual_attributes = set(prediction_attributes)

        missing_attributes = sorted(EXPECTED_ATTRIBUTES - actual_attributes)

        unexpected_attributes = sorted(actual_attributes - EXPECTED_ATTRIBUTES)

        attributes_complete = not missing_attributes and not unexpected_attributes

        scene = prediction["scene_label"]
        scene_valid = scene in EXPECTED_SCENES

        scene_distribution[scene] = scene_distribution.get(scene, 0) + 1

        if not attributes_complete:
            incomplete_predictions.append(
                {
                    "asset_id": asset_id,
                    "filename": filename,
                    "attribute_count": len(actual_attributes),
                    "missing_attributes": missing_attributes,
                    "unexpected_attributes": unexpected_attributes,
                }
            )

        if not scene_valid:
            invalid_scenes.append(
                {
                    "asset_id": asset_id,
                    "filename": filename,
                    "scene_label": scene,
                }
            )

        if attributes_complete and scene_valid:
            complete_predictions.append(asset)

        selected_predictions.append(
            {
                **prediction,
                "filename": filename,
                "attribute_count": len(actual_attributes),
                "attributes_complete": attributes_complete,
                "scene_valid": scene_valid,
                "attributes": prediction_attributes,
            }
        )

    total_assets = len(assets)
    covered_assets = len(predictions)
    complete_assets = len(complete_predictions)

    prediction_coverage = 100.0 * covered_assets / total_assets if total_assets else 0.0

    complete_coverage = 100.0 * complete_assets / total_assets if total_assets else 0.0

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "database": engine.url.database,
        "selection_policy": "latest prediction per asset",
        "summary": {
            "total_assets": total_assets,
            "embedding_records": sum(row["records"] for row in embeddings),
            "total_prediction_records": sum(row["records"] for row in versions),
            "total_attribute_records": len(attributes),
            "assets_with_predictions": covered_assets,
            "assets_with_complete_predictions": complete_assets,
            "missing_prediction_count": len(missing_predictions),
            "incomplete_prediction_count": len(incomplete_predictions),
            "invalid_scene_count": len(invalid_scenes),
            "prediction_coverage_percent": round(
                prediction_coverage,
                2,
            ),
            "complete_coverage_percent": round(
                complete_coverage,
                2,
            ),
            "model_version_count": len(versions),
        },
        "embedding_statistics": embeddings,
        "model_versions": versions,
        "scene_distribution": scene_distribution,
        "missing_predictions": missing_predictions,
        "incomplete_predictions": incomplete_predictions,
        "invalid_scenes": invalid_scenes,
        "selected_predictions": selected_predictions,
    }


def print_report(report):
    """Print a human-readable coverage report."""
    summary = report["summary"]

    print("\n" + "=" * 70)
    print("AESTHETIC PREDICTION COVERAGE AUDIT")
    print("=" * 70)

    print(f"\nDatabase: {report['database']}")
    print(f"Selection policy: {report['selection_policy']}")

    print("\nSUMMARY")

    for key, value in summary.items():
        label = key.replace("_", " ").capitalize()
        print(f"{label:40s}: {value}")

    print("\nEMBEDDING COLLECTIONS")

    for row in report["embedding_statistics"]:
        print(
            f"{row['collection_name']}: "
            f"{row['unique_assets']} assets, "
            f"{row['vector_dim']} dimensions"
        )

    print("\nAESTHETIC MODEL VERSIONS")

    if not report["model_versions"]:
        print("No aesthetic predictions available.")

    for row in report["model_versions"]:
        print(
            f"{row['model_name']} | "
            f"{row['model_version']} | "
            f"{row['unique_assets']} assets | "
            f"{row['records']} records"
        )

    print("\nSCENE DISTRIBUTION")

    for scene, count in sorted(report["scene_distribution"].items()):
        print(f"{scene:20s}: {count}")

    print("\nMISSING PREDICTIONS")

    if not report["missing_predictions"]:
        print("None")

    for asset in report["missing_predictions"]:
        print("-", asset["filename"])

    print("\nINCOMPLETE PREDICTIONS")

    if not report["incomplete_predictions"]:
        print("None")

    for row in report["incomplete_predictions"]:
        print(f"- {row['filename']}: {row['attribute_count']} attributes")
        print("  Missing:", row["missing_attributes"])
        print("  Unexpected:", row["unexpected_attributes"])

    print("\nINVALID SCENE LABELS")

    if not report["invalid_scenes"]:
        print("None")

    for row in report["invalid_scenes"]:
        print(f"- {row['filename']}: {row['scene_label']}")

    print("\nSELECTED PREDICTIONS")

    print(f"{'Filename':18s} {'Scene':15s} {'Score':>10s} {'Attributes':>12s}")

    for row in report["selected_predictions"]:
        print(
            f"{row['filename'][:18]:18s} "
            f"{row['scene_label']:15s} "
            f"{row['overall_score']:10.4f} "
            f"{row['attribute_count']:12d}"
        )


def main():
    parser = argparse.ArgumentParser(description="Audit stored aesthetic predictions.")

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/aesthetic_coverage_audit.json"),
    )

    args = parser.parse_args()

    report = audit_coverage()

    print_report(report)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    print(f"\nAudit report saved to: {args.output}")


if __name__ == "__main__":
    main()
