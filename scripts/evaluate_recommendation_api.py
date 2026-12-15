"""Evaluate recommendation endpoints through real HTTP requests."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

QUERY_ASSET_ID = "f8c9e7a16f5f905672ea24b4f50bebeb50bc22354cf1af224037c6cbfd72cc66"

QUERY_TEXT = "A beautiful mountain landscape"

MISSING_MODEL_VERSION = "nonexistent-model-version"


def build_parser() -> argparse.ArgumentParser:
    """Create command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Evaluate the recommendation REST API."
    )

    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/recommendation_api_evaluation.json"),
    )

    return parser


def execute_request(
    session,
    base_url,
    name,
    method,
    path,
    expected_status,
    timeout,
    payload=None,
):
    """Execute and record one HTTP experiment."""

    started = perf_counter()

    response = session.request(
        method=method,
        url=f"{base_url.rstrip('/')}{path}",
        json=payload,
        timeout=timeout,
    )

    latency_ms = (perf_counter() - started) * 1000.0

    data = response.json()

    print(f"{name:<42} HTTP {response.status_code} {latency_ms:>10.2f} ms")

    assert response.status_code == expected_status, (
        f"{name}: expected {expected_status}, "
        f"received {response.status_code}. "
        f"Response: {data}"
    )

    return {
        "name": name,
        "method": method,
        "path": path,
        "expected_status": expected_status,
        "actual_status": response.status_code,
        "http_latency_ms": latency_ms,
        "response": data,
    }


def validate_recommendations(data):
    """Validate successful recommendation responses."""

    assert data["count"] == len(data["results"])

    assert (
        data["candidates_with_predictions"] + data["candidates_without_predictions"]
        == data["candidate_count"]
    )

    assert data["count"] <= data["candidate_count"]

    scores = [item["recommendation_score"] for item in data["results"]]

    assert all(0.0 <= score <= 1.0 for score in scores)

    assert scores == sorted(
        scores,
        reverse=True,
    )

    asset_ids = [item["asset_id"] for item in data["results"]]

    assert len(asset_ids) == len(set(asset_ids))

    for rank, item in enumerate(
        data["results"],
        start=1,
    ):
        assert item["rank"] == rank
        assert item["explanation"]

        contributions = item["contributions"]

        total_contribution = sum(contributions.values())

        assert abs(total_contribution - item["recommendation_score"]) < 1e-6


def build_payload(model_version):
    """Build the default recommendation request."""

    return {
        "retrieval": {
            "query": QUERY_TEXT,
            "top_k": 20,
            "candidate_k": 20,
            "visual_weight": 0.5,
            "semantic_weight": 0.5,
            "rrf_k": 60,
            "exclude_self": True,
        },
        "top_k": 5,
        "target_scene": "landscape",
        "context_matching_mode": "exact",
        "weights": {
            "retrieval": 0.60,
            "aesthetic": 0.25,
            "context": 0.15,
        },
        "aesthetic_model_name": "scene-aware-vit",
        "aesthetic_model_version": model_version,
        "missing_prediction_policy": "retrieval_only",
    }


def main():
    """Run real HTTP recommendation experiments."""

    args = build_parser().parse_args()

    experiments = []

    with requests.Session() as session:

        def run(
            name,
            method,
            path,
            expected_status=200,
            payload=None,
        ):
            result = execute_request(
                session=session,
                base_url=args.base_url,
                name=name,
                method=method,
                path=path,
                expected_status=expected_status,
                timeout=args.timeout,
                payload=payload,
            )

            experiments.append(result)

            return result["response"]

        def recommend(
            name,
            payload,
            expected_status=200,
        ):
            data = run(
                name,
                "POST",
                "/recommendation/recommend",
                expected_status,
                payload,
            )

            if expected_status == 200:
                validate_recommendations(data)

            return data

        print("=" * 75)
        print("REAL HTTP RECOMMENDATION EVALUATION")
        print("=" * 75)

        # H01: Application health.
        run(
            "H01 - Health",
            "GET",
            "/health",
        )

        # H02: Configuration.
        config = run(
            "H02 - Configuration",
            "GET",
            "/recommendation/config",
        )

        assert config["default_top_k"] == 5
        assert config["default_candidate_k"] == 20
        assert len(config["supported_scenes"]) == 10

        # H03: Initial resource statistics.
        initial_stats = run(
            "H03 - Initial statistics",
            "GET",
            "/recommendation/stats",
        )

        assert initial_stats["total_assets"] == 20
        assert initial_stats["dinov2_vectors"] == 20
        assert initial_stats["clip_vectors"] == 20
        assert initial_stats["predicted_assets"] == 20
        assert initial_stats["attribute_predictions"] == 220
        assert initial_stats["clip_loaded"] is False

        models = [
            model
            for model in initial_stats["available_aesthetic_models"]
            if model["model_name"] == "scene-aware-vit"
        ]

        assert len(models) == 1

        model_version = models[0]["model_version"]

        base = build_payload(model_version)

        # H04: Indexed image recommendation.
        image_payload = deepcopy(base)

        image_payload["retrieval"].pop("query")

        image_payload["retrieval"]["asset_id"] = QUERY_ASSET_ID

        image_result = recommend(
            "H04 - Indexed image recommendation",
            image_payload,
        )

        assert image_result["candidate_count"] == 19
        assert image_result["count"] == 5

        assert all(
            item["asset_id"] != QUERY_ASSET_ID for item in image_result["results"]
        )

        # H05: Text recommendation.
        text_result = recommend(
            "H05 - Text recommendation",
            base,
        )

        assert text_result["candidate_count"] == 20
        assert text_result["count"] == 5

        # H06: Hybrid recommendation.
        hybrid_payload = deepcopy(base)

        hybrid_payload["retrieval"]["asset_id"] = QUERY_ASSET_ID

        hybrid_result = recommend(
            "H06 - Hybrid recommendation",
            hybrid_payload,
        )

        assert hybrid_result["candidate_count"] == 19
        assert hybrid_result["count"] == 5

        # H07: Confidence-weighted context.
        confidence_payload = deepcopy(hybrid_payload)

        confidence_payload["context_matching_mode"] = "confidence_weighted"

        confidence_result = recommend(
            "H07 - Confidence-weighted context",
            confidence_payload,
        )

        assert confidence_result["context_matching_mode"] == "confidence_weighted"

        # H08: Valid metadata filter.
        filtered_payload = deepcopy(hybrid_payload)

        filtered_payload["retrieval"]["filters"] = {
            "image_format": "JPEG",
            "orientation": "square",
            "max_file_size_bytes": 12737,
        }

        filtered_result = recommend(
            "H08 - Metadata filtering",
            filtered_payload,
        )

        assert filtered_result["candidate_count"] == 10
        assert filtered_result["count"] == 5

        # H09: Empty candidate pool.
        empty_payload = deepcopy(hybrid_payload)

        empty_payload["retrieval"]["filters"] = {
            "image_format": "PNG",
        }

        empty_result = recommend(
            "H09 - Empty candidate pool",
            empty_payload,
        )

        assert empty_result["candidate_count"] == 0
        assert empty_result["count"] == 0
        assert empty_result["results"] == []

        # H10-H12: Missing prediction policies.
        policies = [
            ("H10", "retrieval_only"),
            ("H11", "redistribute"),
            ("H12", "exclude"),
        ]

        for experiment_id, policy in policies:
            missing_payload = deepcopy(hybrid_payload)

            missing_payload["aesthetic_model_version"] = MISSING_MODEL_VERSION

            missing_payload["missing_prediction_policy"] = policy

            result = recommend(
                f"{experiment_id} - Missing: {policy}",
                missing_payload,
            )

            assert result["candidate_count"] == 19

            assert result["candidates_with_predictions"] == 0

            assert result["candidates_without_predictions"] == 19

            if policy == "exclude":
                assert result["count"] == 0
                assert result["excluded_candidates"] == 19

            else:
                assert result["count"] == 5

                for item in result["results"]:
                    assert item["effective_weights"]["retrieval"] == 1.0

                    assert item["aesthetic_prediction_available"] is False

        # H13: Unknown indexed asset.
        unknown_payload = deepcopy(image_payload)

        unknown_payload["retrieval"]["asset_id"] = "0" * 64

        recommend(
            "H13 - Unknown indexed asset",
            unknown_payload,
            expected_status=404,
        )

        # H14: Invalid scene.
        invalid_scene = deepcopy(base)

        invalid_scene["target_scene"] = "invalid"

        recommend(
            "H14 - Invalid scene",
            invalid_scene,
            expected_status=422,
        )

        # H15: Invalid top_k.
        invalid_top_k = deepcopy(base)

        invalid_top_k["top_k"] = 0

        recommend(
            "H15 - Invalid top_k",
            invalid_top_k,
            expected_status=422,
        )

        # H16: Missing query.
        missing_query = deepcopy(base)

        missing_query["retrieval"].pop("query")

        recommend(
            "H16 - Missing query",
            missing_query,
            expected_status=422,
        )

        # H17: Final resource statistics.
        final_stats = run(
            "H17 - Final statistics",
            "GET",
            "/recommendation/stats",
        )

        assert final_stats["clip_loaded"] is True

        count_fields = [
            "total_assets",
            "dinov2_vectors",
            "clip_vectors",
            "aesthetic_predictions",
            "predicted_assets",
            "attribute_predictions",
        ]

        for field in count_fields:
            assert initial_stats[field] == final_stats[field]

    report = {
        "base_url": args.base_url,
        "model_version": model_version,
        "passed_experiments": len(experiments),
        "total_experiments": 17,
        "resource_counts_unchanged": True,
        "experiments": experiments,
    }

    assert len(experiments) == 17

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("Recommendation invariants: PASSED")
    print("Missing prediction policies: PASSED")
    print("Context mode propagation: PASSED")
    print("Lazy CLIP loading: PASSED")
    print("Resource count stability: PASSED")
    print("HTTP error handling: PASSED")
    print("Passed experiments: 17/17")
    print("Report:", args.output)


if __name__ == "__main__":
    main()
