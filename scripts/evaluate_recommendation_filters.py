"""Evaluate metadata filtering in the recommendation engine."""

import json
from pathlib import Path
from statistics import median_low

import torch
from sqlalchemy import select, text

from visual_asset_intelligence.database.models import Asset
from visual_asset_intelligence.database.session import create_session
from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.recommendation.engine import (
    RecommendationEngine,
)
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
)

MODEL_NAME = "scene-aware-vit"

MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)

OUTPUT_PATH = Path("outputs/recommendation_filter_evaluation.json")


def load_asset_metadata():
    """Load real metadata for independent filter validation."""

    with create_session() as session:
        database = session.scalar(text("SELECT current_database()"))

        assert database == "visual_asset_intelligence"

        records = session.scalars(select(Asset).order_by(Asset.asset_id)).all()

        assets = {
            record.asset_id: {
                "filename": record.filename,
                "width": record.width,
                "height": record.height,
                "image_format": record.image_format,
                "aspect_ratio": record.aspect_ratio,
                "file_size_bytes": record.file_size_bytes,
            }
            for record in records
        }

    assert len(assets) == 20

    query_ids = [
        asset_id
        for asset_id, metadata in assets.items()
        if metadata["filename"] == "1042.jpg"
    ]

    assert len(query_ids) == 1

    return assets, query_ids[0]


def matches_filters(metadata, filters):
    """Independently validate metadata using Python."""

    if not filters:
        return True

    width = metadata["width"]
    height = metadata["height"]

    checks = {
        "min_width": lambda value: width >= value,
        "max_width": lambda value: width <= value,
        "min_height": lambda value: height >= value,
        "max_height": lambda value: height <= value,
        "image_format": lambda value: metadata["image_format"] == value,
        "min_aspect_ratio": lambda value: metadata["aspect_ratio"] >= value,
        "max_aspect_ratio": lambda value: metadata["aspect_ratio"] <= value,
        "max_file_size_bytes": lambda value: metadata["file_size_bytes"] <= value,
        "orientation": lambda value: (
            (value == "landscape" and width > height)
            or (value == "portrait" and width < height)
            or (value == "square" and width == height)
        ),
    }

    return all(checks[name](value) for name, value in filters.items())


def build_request(query_asset_id, filters):
    """Build a filtered recommendation request."""

    return RecommendationRequest(
        retrieval={
            "asset_id": query_asset_id,
            "query": "A beautiful mountain landscape",
            "top_k": 20,
            "candidate_k": 20,
            "visual_weight": 0.5,
            "semantic_weight": 0.5,
            "rrf_k": 60,
            "exclude_self": True,
            "filters": filters,
        },
        top_k=19,
        target_scene="landscape",
        context_matching_mode="exact",
        aesthetic_model_name=MODEL_NAME,
        aesthetic_model_version=MODEL_VERSION,
        missing_prediction_policy="retrieval_only",
    )


def validate_response(response, expected_ids):
    """Verify all eligible assets are returned."""

    returned_ids = {item.asset_id for item in response.results}

    assert response.candidate_count == len(expected_ids)

    assert response.count == len(expected_ids)

    assert returned_ids == expected_ids

    assert len(returned_ids) == len(response.results)

    assert response.candidates_with_predictions == len(expected_ids)

    assert response.candidates_without_predictions == 0

    assert response.excluded_candidates == 0

    assert [item.rank for item in response.results] == list(
        range(1, response.count + 1)
    )

    scores = [item.recommendation_score for item in response.results]

    assert scores == sorted(scores, reverse=True)

    for item in response.results:
        assert item.aesthetic_prediction_available

        assert item.explanation

        assert 0.0 <= item.recommendation_score <= 1.0

        contributions = item.contributions

        assert (
            abs(
                contributions.retrieval
                + contributions.aesthetic
                + contributions.context
                - item.recommendation_score
            )
            < 1e-8
        )


def main():
    """Run controlled metadata filtering experiments."""

    torch.set_num_threads(4)

    assets, query_asset_id = load_asset_metadata()

    median_size = median_low(
        [
            metadata["file_size_bytes"]
            for asset_id, metadata in assets.items()
            if asset_id != query_asset_id
        ]
    )

    scenarios = {
        "no_filters": None,
        "jpeg_only": {
            "image_format": "JPEG",
        },
        "png_only": {
            "image_format": "PNG",
        },
        "square_orientation": {
            "orientation": "square",
        },
        "portrait_orientation": {
            "orientation": "portrait",
        },
        "minimum_width_256": {
            "min_width": 256,
        },
        "minimum_width_257": {
            "min_width": 257,
        },
        "median_file_size": {
            "max_file_size_bytes": median_size,
        },
        "combined_valid": {
            "image_format": "JPEG",
            "orientation": "square",
            "min_width": 256,
            "max_width": 256,
            "min_height": 256,
            "max_height": 256,
            "min_aspect_ratio": 1.0,
            "max_aspect_ratio": 1.0,
        },
        "combined_incompatible": {
            "image_format": "JPEG",
            "orientation": "portrait",
        },
    }

    print("CPU threads:", torch.get_num_threads())
    print("Indexed assets:", len(assets))
    print("Median file size:", median_size, "bytes")

    manager = VectorStoreManager()

    experiments = []

    try:
        engine = RecommendationEngine(HybridSearchEngine(manager))

        # Warm up the model before measured experiments.

        engine.recommend(build_request(query_asset_id, None))

        for name, filters in scenarios.items():
            expected_ids = {
                asset_id
                for asset_id, metadata in assets.items()
                if asset_id != query_asset_id and matches_filters(metadata, filters)
            }

            request = build_request(
                query_asset_id,
                filters,
            )

            response = engine.recommend(request)

            validate_response(
                response,
                expected_ids,
            )

            print("\n" + "=" * 70)
            print(name)
            print("=" * 70)

            print("Filters:", filters)
            print("Expected candidates:", len(expected_ids))
            print("Actual candidates:", response.candidate_count)
            print("Returned:", response.count)
            print("Validation: PASSED")

            print(f"Retrieval latency: {response.retrieval_latency_ms:.4f} ms")

            print(f"Metadata latency: {response.metadata_latency_ms:.4f} ms")

            print(f"Total latency: {response.total_latency_ms:.4f} ms")

            for item in response.results[:5]:
                metadata = assets[item.asset_id]

                print(
                    f"  {item.rank}. "
                    f"{item.filename:15} "
                    f"{metadata['file_size_bytes']:8} bytes "
                    f"score={item.recommendation_score:.4f}"
                )

            experiments.append(
                {
                    "name": name,
                    "filters": filters,
                    "expected_count": len(expected_ids),
                    "expected_asset_ids": sorted(expected_ids),
                    "response": response.model_dump(mode="json"),
                }
            )

        assert len(experiments) == 10

        results = {experiment["name"]: experiment for experiment in experiments}

        assert results["no_filters"]["expected_count"] == 19

        for name in (
            "png_only",
            "portrait_orientation",
            "minimum_width_257",
            "combined_incompatible",
        ):
            assert results[name]["expected_count"] == 0

        assert 0 < results["median_file_size"]["expected_count"] < 19

    finally:
        manager.close()

    report = {
        "asset_count": len(assets),
        "query_asset_id": query_asset_id,
        "median_file_size_bytes": median_size,
        "cpu_threads": torch.get_num_threads(),
        "experiment_count": len(experiments),
        "experiments": experiments,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 85)
    print("METADATA FILTERING SUMMARY")
    print("=" * 85)

    print(f"{'Experiment':30} {'Expected':>9} {'Returned':>9} {'Latency ms':>12}")

    for experiment in experiments:
        response = experiment["response"]

        print(
            f"{experiment['name']:30} "
            f"{experiment['expected_count']:9d} "
            f"{response['count']:9d} "
            f"{response['total_latency_ms']:12.4f}"
        )

    print("\nExperiments:", len(experiments))
    print("Validation failures: 0")
    print("Report:", OUTPUT_PATH)
    print("All metadata filtering experiments: PASSED")


if __name__ == "__main__":
    main()
