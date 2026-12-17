"""Evaluate stored IAQA and scene predictions against references."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from sqlalchemy import text

from visual_asset_intelligence.database.session import get_engine
from visual_asset_intelligence.evaluation.aesthetic_metrics import (
    calculate_regression_metrics,
)
from visual_asset_intelligence.evaluation.context_metrics import (
    calculate_scene_metrics,
)
from visual_asset_intelligence.evaluation.ground_truth import (
    load_ground_truth,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    dataset = load_ground_truth(args.manifest)

    with get_engine().connect() as connection:
        database = connection.execute(text("SELECT current_database()")).scalar()

        if database != "visual_asset_intelligence_evaluation":
            raise RuntimeError(f"Unexpected evaluation database: {database}")

        predictions = (
            connection.execute(
                text("""
                SELECT
                    id,
                    asset_id,
                    overall_score,
                    scene_label,
                    model_name,
                    model_version
                FROM aesthetic_predictions
            """)
            )
            .mappings()
            .all()
        )

        attribute_rows = (
            connection.execute(
                text("""
                SELECT
                    prediction_id,
                    attribute_name,
                    score
                FROM attribute_predictions
            """)
            )
            .mappings()
            .all()
        )

    prediction_map = {}

    for row in predictions:
        asset_id = row["asset_id"]

        if asset_id in prediction_map:
            raise ValueError(f"Multiple predictions for asset: {asset_id}")

        prediction_map[asset_id] = row

    if set(prediction_map) != dataset.asset_ids:
        raise ValueError("Prediction and reference IDs differ")

    versions = {(row["model_name"], row["model_version"]) for row in predictions}

    if len(versions) != 1:
        raise ValueError("Multiple IAQA model versions")

    model_name, model_version = next(iter(versions))

    attribute_map = {}

    for row in attribute_rows:
        prediction_id = row["prediction_id"]
        name = row["attribute_name"]

        values = attribute_map.setdefault(
            prediction_id,
            {},
        )

        if name in values:
            raise ValueError("Duplicate attribute prediction")

        values[name] = row["score"]

    records = list(dataset.records.values())

    for record in records:
        prediction_id = prediction_map[record.asset_id]["id"]

        predicted_attributes = attribute_map.get(
            prediction_id,
            {},
        )

        if set(predicted_attributes) != set(record.attributes):
            raise ValueError(f"Incomplete attributes: {record.asset_id}")

    overall = calculate_regression_metrics(
        [record.overall_score for record in records],
        [prediction_map[record.asset_id]["overall_score"] for record in records],
    )

    attribute_metrics = {}

    for name in records[0].attributes:
        reference_values = []
        predicted_values = []

        for record in records:
            prediction_id = prediction_map[record.asset_id]["id"]

            reference_values.append(record.attributes[name])

            predicted_values.append(attribute_map[prediction_id][name])

        attribute_metrics[name] = asdict(
            calculate_regression_metrics(
                reference_values,
                predicted_values,
            )
        )

    scene_records = [record for record in records if record.scene_label is not None]

    scene_metrics = calculate_scene_metrics(
        [record.scene_label for record in scene_records],
        [prediction_map[record.asset_id]["scene_label"] for record in scene_records],
    )

    attribute_srcc = [
        metrics["srcc"]
        for metrics in attribute_metrics.values()
        if metrics["srcc"] is not None
    ]

    report = {
        "dataset": "AADB",
        "manifest_sha256": dataset.manifest_sha256,
        "asset_count": len(records),
        "database": database,
        "model_name": model_name,
        "model_version": model_version,
        "overall": asdict(overall),
        "attributes": attribute_metrics,
        "mean_attribute_srcc": (
            sum(attribute_srcc) / len(attribute_srcc) if attribute_srcc else None
        ),
        "valid_attribute_srcc_count": len(attribute_srcc),
        "scene_coverage": dataset.scene_coverage,
        "scene_classification": asdict(scene_metrics),
    }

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

    print("\nOVERALL AESTHETIC PREDICTION")

    for name, value in asdict(overall).items():
        print(f"{name}: {value}")

    print("\nATTRIBUTE PREDICTION")

    for name, metrics in attribute_metrics.items():
        print(
            name,
            "SRCC:",
            metrics["srcc"],
            "MAE:",
            metrics["mae"],
        )

    print(
        "\nMean attribute SRCC:",
        report["mean_attribute_srcc"],
    )

    print("\nSCENE CLASSIFICATION")
    print("Samples:", scene_metrics.sample_count)
    print("Accuracy:", scene_metrics.accuracy)
    print("Balanced accuracy:", scene_metrics.balanced_accuracy)
    print("Macro-F1:", scene_metrics.macro_f1)
    print("Weighted-F1:", scene_metrics.weighted_f1)

    print("\nReport:", args.output)
    print("PREDICTION EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
