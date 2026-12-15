"""Evaluate recommendation policies without modifying stored predictions."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from sqlalchemy import func, select, text

from visual_asset_intelligence.database.models import Asset
from visual_asset_intelligence.database.models.aesthetic import (
    AestheticPredictionRecord,
    AttributePredictionRecord,
)
from visual_asset_intelligence.database.repositories.aesthetic_repository import (
    AestheticRepository,
)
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
    RecommendationWeights,
)

MODEL_NAME = "scene-aware-vit"

MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)

UNAVAILABLE_VERSION = "integration-test-unavailable-version"

POLICIES = (
    "retrieval_only",
    "redistribute",
    "exclude",
)

MISSING_FILENAMES = (
    "297.jpg",
    "34.jpg",
    "790.jpg",
)

OUTPUT_PATH = Path("outputs/missing_prediction_policy_evaluation.json")


def database_snapshot():
    """Read database counts without modifying records."""

    with create_session() as session:
        database = session.scalar(text("SELECT current_database()"))

        assert database == "visual_asset_intelligence"

        return {
            "assets": session.scalar(select(func.count()).select_from(Asset)),
            "predictions": session.scalar(
                select(func.count()).select_from(AestheticPredictionRecord)
            ),
            "attributes": session.scalar(
                select(func.count()).select_from(AttributePredictionRecord)
            ),
        }


def get_asset_ids():
    """Find query asset and simulated missing assets."""

    filenames = (
        "1042.jpg",
        *MISSING_FILENAMES,
    )

    with create_session() as session:
        rows = session.execute(
            select(Asset.filename, Asset.asset_id).where(Asset.filename.in_(filenames))
        ).all()

    assert len(rows) == len(filenames)

    assets = dict(rows)

    assert set(assets) == set(filenames)

    query_asset_id = assets["1042.jpg"]

    missing_ids = {assets[name] for name in MISSING_FILENAMES}

    return query_asset_id, missing_ids


def build_request(
    asset_id,
    policy,
    model_version=MODEL_VERSION,
    weights=None,
):
    """Build a controlled recommendation request."""

    return RecommendationRequest(
        retrieval={
            "asset_id": asset_id,
            "query": "A beautiful mountain landscape",
            "top_k": 20,
            "candidate_k": 20,
            "visual_weight": 0.5,
            "semantic_weight": 0.5,
            "rrf_k": 60,
            "exclude_self": True,
        },
        top_k=19,
        target_scene="landscape",
        context_matching_mode="exact",
        aesthetic_model_name=MODEL_NAME,
        aesthetic_model_version=model_version,
        missing_prediction_policy=policy,
        weights=weights
        or RecommendationWeights(
            retrieval=0.60,
            aesthetic=0.25,
            context=0.15,
        ),
    )


def validate_response(
    response,
    expected_missing,
    expected_excluded,
):
    """Validate candidate accounting and score invariants."""

    assert response.candidate_count == 19

    assert response.candidates_without_predictions == expected_missing

    assert response.candidates_with_predictions == 19 - expected_missing

    assert response.excluded_candidates == expected_excluded

    assert response.count == 19 - expected_excluded

    scores = [item.recommendation_score for item in response.results]

    assert scores == sorted(scores, reverse=True)

    for item in response.results:
        weights = item.effective_weights

        assert abs(weights.retrieval + weights.aesthetic + weights.context - 1.0) < 1e-8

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

        assert item.explanation

        if not item.aesthetic_prediction_available:
            assert item.overall_aesthetic_score is None
            assert item.components.aesthetic is None
            assert item.components.context is None

            assert weights.retrieval == 1.0
            assert weights.aesthetic == 0.0
            assert weights.context == 0.0

            assert abs(item.recommendation_score - item.components.retrieval) < 1e-8


def record_experiment(
    name,
    response,
    expected_missing,
    expected_excluded,
):
    """Validate and record experiment results."""

    validate_response(
        response,
        expected_missing,
        expected_excluded,
    )

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

    print("Candidates:", response.candidate_count)
    print(
        "Available predictions:",
        response.candidates_with_predictions,
    )
    print(
        "Missing predictions:",
        response.candidates_without_predictions,
    )
    print("Excluded:", response.excluded_candidates)
    print("Returned:", response.count)

    print(
        f"\n{'Rank':>4} "
        f"{'Image':15} "
        f"{'Prediction':>12} "
        f"{'Retrieval':>10} "
        f"{'Aesthetic':>10} "
        f"{'Context':>10} "
        f"{'Final':>10}"
    )

    for item in response.results[:5]:
        weights = item.effective_weights

        print(
            f"{item.rank:4d} "
            f"{item.filename:15} "
            f"{str(item.aesthetic_prediction_available):>12} "
            f"{weights.retrieval:10.4f} "
            f"{weights.aesthetic:10.4f} "
            f"{weights.context:10.4f} "
            f"{item.recommendation_score:10.4f}"
        )

    print("\nReturned candidates with missing predictions:")

    for item in response.results:
        if not item.aesthetic_prediction_available:
            print(
                f"  {item.filename}: "
                f"rank={item.rank}, "
                f"score={item.recommendation_score:.4f}"
            )

    return {
        "name": name,
        "response": response.model_dump(mode="json"),
    }


def main():
    """Run controlled missing prediction experiments."""

    torch.set_num_threads(4)

    before = database_snapshot()

    query_asset_id, missing_ids = get_asset_ids()

    print("Database before experiments:", before)
    print("CPU threads:", torch.get_num_threads())
    print("Simulated missing images:", MISSING_FILENAMES)

    manager = VectorStoreManager()

    experiments = []

    original_get_latest_batch = AestheticRepository.get_latest_batch

    def partial_prediction_batch(
        repository,
        asset_ids,
        model_name,
        model_version,
    ):
        """Read real records and hide selected results in memory."""

        predictions = original_get_latest_batch(
            repository,
            asset_ids,
            model_name,
            model_version,
        )

        return {
            asset_id: prediction
            for asset_id, prediction in predictions.items()
            if asset_id not in missing_ids
        }

    try:
        engine = RecommendationEngine(HybridSearchEngine(manager))

        # Group 1: complete prediction coverage.

        complete_results = []

        for policy in POLICIES:
            response = engine.recommend(
                build_request(
                    query_asset_id,
                    policy,
                )
            )

            complete_results.append(response.results)

            experiments.append(
                record_experiment(
                    f"complete_{policy}",
                    response,
                    expected_missing=0,
                    expected_excluded=0,
                )
            )

        assert complete_results[0] == complete_results[1] == complete_results[2]

        # Group 2: three predictions hidden in memory.

        with patch.object(
            AestheticRepository,
            "get_latest_batch",
            new=partial_prediction_batch,
        ):
            for policy in POLICIES:
                response = engine.recommend(
                    build_request(
                        query_asset_id,
                        policy,
                    )
                )

                expected_excluded = 3 if policy == "exclude" else 0

                experiments.append(
                    record_experiment(
                        f"partial_{policy}",
                        response,
                        expected_missing=3,
                        expected_excluded=expected_excluded,
                    )
                )

                returned_ids = {item.asset_id for item in response.results}

                if policy == "exclude":
                    assert not (returned_ids & missing_ids)
                else:
                    assert missing_ids <= returned_ids

        # Group 3: genuinely unavailable model version.

        for policy in POLICIES:
            response = engine.recommend(
                build_request(
                    query_asset_id,
                    policy,
                    model_version=UNAVAILABLE_VERSION,
                )
            )

            experiments.append(
                record_experiment(
                    f"unavailable_version_{policy}",
                    response,
                    expected_missing=19,
                    expected_excluded=(19 if policy == "exclude" else 0),
                )
            )

        # Group 4: no retrieval fallback permitted.

        response = engine.recommend(
            build_request(
                query_asset_id,
                "retrieval_only",
                model_version=UNAVAILABLE_VERSION,
                weights=RecommendationWeights(
                    retrieval=0.0,
                    aesthetic=0.7,
                    context=0.3,
                ),
            )
        )

        experiments.append(
            record_experiment(
                "retrieval_fallback_disabled",
                response,
                expected_missing=19,
                expected_excluded=19,
            )
        )

        assert len(experiments) == 10

    finally:
        manager.close()

    after = database_snapshot()

    assert before == after

    report = {
        "database_before": before,
        "database_after": after,
        "database_counts_unchanged": before == after,
        "simulated_missing_filenames": MISSING_FILENAMES,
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
    print("MISSING PREDICTION POLICY SUMMARY")
    print("=" * 85)

    print(f"{'Experiment':40} {'Missing':>8} {'Excluded':>9} {'Returned':>9}")

    for experiment in experiments:
        response = experiment["response"]

        print(
            f"{experiment['name']:40} "
            f"{response['candidates_without_predictions']:8d} "
            f"{response['excluded_candidates']:9d} "
            f"{response['count']:9d}"
        )

    print("\nDatabase after experiments:", after)
    print("Database counts unchanged: PASSED")
    print("Experiments:", len(experiments))
    print("Validation failures: 0")
    print("Report:", OUTPUT_PATH)
    print("\nAll missing prediction experiments: PASSED")


if __name__ == "__main__":
    main()
