"""Evaluate recommendation behavior using real indexed assets."""

import json
from pathlib import Path
from time import perf_counter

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
    RecommendationWeights,
)

MODEL_NAME = "scene-aware-vit"

MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)

QUERY = "A beautiful mountain landscape"

TOP_K = 5
CANDIDATE_K = 20

SCENES = (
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
)

OUTPUT_PATH = Path("outputs/recommendation_integration_evaluation.json")

STRATEGIES = {
    "retrieval_baseline": {
        "retrieval": 1.0,
        "aesthetic": 0.0,
        "context": 0.0,
    },
    "aesthetic_aware": {
        "retrieval": 0.75,
        "aesthetic": 0.25,
        "context": 0.0,
    },
    "context_aware": {
        "retrieval": 0.60,
        "aesthetic": 0.25,
        "context": 0.15,
    },
}


def get_query_asset_id():
    """Find the indexed query image."""

    with create_session() as session:
        database = session.scalar(text("SELECT current_database()"))

        if database != "visual_asset_intelligence":
            raise RuntimeError(f"Unexpected database: {database}")

        asset_ids = session.scalars(
            select(Asset.asset_id)
            .where(Asset.filename == "1042.jpg")
            .order_by(Asset.asset_id)
        ).all()

        if len(asset_ids) != 1:
            raise RuntimeError("Expected exactly one indexed 1042.jpg.")

        return asset_ids[0]


def build_retrieval_request(mode, asset_id):
    """Build retrieval parameters for each modality."""

    retrieval = {
        "top_k": CANDIDATE_K,
        "candidate_k": CANDIDATE_K,
        "rrf_k": 60,
        "exclude_self": True,
    }

    if mode == "text_only":
        retrieval.update(
            query=QUERY,
            visual_weight=0.0,
            semantic_weight=1.0,
        )

    elif mode == "image_only":
        retrieval.update(
            asset_id=asset_id,
            visual_weight=1.0,
            semantic_weight=0.0,
        )

    elif mode == "hybrid":
        retrieval.update(
            asset_id=asset_id,
            query=QUERY,
            visual_weight=0.5,
            semantic_weight=0.5,
        )

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return retrieval


def build_request(
    mode,
    asset_id,
    strategy,
    target_scene="landscape",
    matching_mode="exact",
):
    """Build a recommendation experiment request."""

    return RecommendationRequest(
        retrieval=build_retrieval_request(
            mode,
            asset_id,
        ),
        top_k=TOP_K,
        target_scene=target_scene,
        context_matching_mode=matching_mode,
        aesthetic_model_name=MODEL_NAME,
        aesthetic_model_version=MODEL_VERSION,
        missing_prediction_policy="retrieval_only",
        weights=RecommendationWeights(**STRATEGIES[strategy]),
    )


def validate_response(response, request):
    """Check response invariants."""

    assert response.count == len(response.results)

    assert response.count <= request.top_k

    assert (
        response.candidates_with_predictions + response.candidates_without_predictions
        == response.candidate_count
    )

    assert response.candidates_without_predictions == 0

    assert response.excluded_candidates == 0

    ids = [item.asset_id for item in response.results]

    assert len(ids) == len(set(ids))

    if request.retrieval.asset_id is not None:
        assert request.retrieval.asset_id not in ids

    assert [item.rank for item in response.results] == list(
        range(1, response.count + 1)
    )

    scores = [item.recommendation_score for item in response.results]

    assert scores == sorted(scores, reverse=True)

    for item in response.results:
        assert item.aesthetic_prediction_available

        assert item.aesthetic_model_version == MODEL_VERSION

        assert 0.0 <= item.recommendation_score <= 1.0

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


def calculate_metrics(response):
    """Calculate descriptive recommendation metrics."""

    results = response.results

    aesthetic_scores = [
        item.overall_aesthetic_score
        for item in results
        if item.overall_aesthetic_score is not None
    ]

    scene_matches = sum(item.scene_label == response.target_scene for item in results)

    scene_match_rate = (
        scene_matches / len(results)
        if results and response.target_scene is not None
        else None
    )

    return {
        "returned_results": len(results),
        "candidate_count": response.candidate_count,
        "mean_aesthetic_score": (
            sum(aesthetic_scores) / len(aesthetic_scores) if aesthetic_scores else None
        ),
        "predicted_scene_match_rate": scene_match_rate,
        "top1_scene_match": (
            results[0].scene_label == response.target_scene
            if results and response.target_scene is not None
            else None
        ),
        "mean_absolute_rank_change": (
            sum(abs(item.retrieval_rank - item.rank) for item in results) / len(results)
            if results
            else None
        ),
    }


def run_experiment(engine, name, request):
    """Execute and record one real integration experiment."""

    response = engine.recommend(request)

    validate_response(response, request)

    metrics = calculate_metrics(response)

    print("\n" + "=" * 95)
    print(name)
    print("=" * 95)

    print(
        f"{'Rank':>4} "
        f"{'Image':15} "
        f"{'Old':>4} "
        f"{'Scene':15} "
        f"{'Retrieval':>10} "
        f"{'Aesthetic':>10} "
        f"{'Context':>10} "
        f"{'Final':>10}"
    )

    for item in response.results:
        aesthetic = item.components.aesthetic
        context = item.components.context

        aesthetic_text = f"{aesthetic:.4f}" if aesthetic is not None else "N/A"

        context_text = f"{context:.4f}" if context is not None else "N/A"

        print(
            f"{item.rank:4d} "
            f"{item.filename:15} "
            f"{item.retrieval_rank:4d} "
            f"{item.scene_label or 'N/A':15} "
            f"{item.components.retrieval:10.4f} "
            f"{aesthetic_text:>10} "
            f"{context_text:>10} "
            f"{item.recommendation_score:10.4f}"
        )

    print("\nMetrics:")

    for key, value in metrics.items():
        print(f"  {key}: {value}")

    print(f"  total_latency_ms: {response.total_latency_ms:.4f}")

    return {
        "name": name,
        "request": request.model_dump(mode="json"),
        "metrics": metrics,
        "response": response.model_dump(mode="json"),
    }


def compare_with_baseline(experiments):
    """Compare top-k overlap within each retrieval modality."""

    baselines = {}

    for experiment in experiments:
        name = experiment["name"]

        if name.endswith("_retrieval_baseline"):
            mode = name.removesuffix("_retrieval_baseline")

            baselines[mode] = {
                item["asset_id"] for item in experiment["response"]["results"]
            }

    for experiment in experiments:
        name = experiment["name"]

        mode = next(
            (mode for mode in baselines if name.startswith(f"{mode}_")),
            None,
        )

        if mode is None:
            continue

        current_ids = {item["asset_id"] for item in experiment["response"]["results"]}

        baseline_ids = baselines[mode]

        intersection = current_ids & baseline_ids
        union = current_ids | baseline_ids

        experiment["metrics"]["baseline_overlap"] = len(intersection)

        experiment["metrics"]["baseline_jaccard"] = (
            len(intersection) / len(union) if union else 1.0
        )


def main():
    """Run real recommendation integration experiments."""

    torch.set_num_threads(4)

    print("PyTorch:", torch.__version__)
    print("CPU threads:", torch.get_num_threads())

    asset_id = get_query_asset_id()

    print("Query asset:", asset_id)
    print("Text query:", QUERY)

    manager = VectorStoreManager()

    experiments = []

    try:
        engine = RecommendationEngine(HybridSearchEngine(manager))

        print("\nWarming up recommendation engine...")

        warmup = build_request(
            "text_only",
            asset_id,
            "context_aware",
        )

        warmup_response = engine.recommend(warmup)

        validate_response(warmup_response, warmup)

        print(
            "First request latency:",
            round(warmup_response.total_latency_ms, 4),
            "ms",
        )

        start = perf_counter()

        # Experiment group 1:
        # Three retrieval modes and three ranking strategies.

        for mode in (
            "text_only",
            "image_only",
            "hybrid",
        ):
            for strategy in STRATEGIES:
                request = build_request(
                    mode,
                    asset_id,
                    strategy,
                )

                experiment = run_experiment(
                    engine,
                    f"{mode}_{strategy}",
                    request,
                )

                experiments.append(experiment)

        # Experiment group 2:
        # Exact and confidence-weighted scene matching.

        for mode in (
            "text_only",
            "image_only",
            "hybrid",
        ):
            request = build_request(
                mode,
                asset_id,
                "context_aware",
                matching_mode="confidence_weighted",
            )

            experiments.append(
                run_experiment(
                    engine,
                    f"{mode}_confidence_weighted",
                    request,
                )
            )

        # Experiment group 3:
        # All ten target scene classes.

        for scene in SCENES:
            request = build_request(
                "hybrid",
                asset_id,
                "context_aware",
                target_scene=scene,
            )

            experiments.append(
                run_experiment(
                    engine,
                    f"scene_sweep_{scene}",
                    request,
                )
            )

        # Experiment group 4:
        # Recommendation without target context.

        request = build_request(
            "hybrid",
            asset_id,
            "context_aware",
            target_scene=None,
        )

        experiments.append(
            run_experiment(
                engine,
                "hybrid_without_context",
                request,
            )
        )

        elapsed_seconds = perf_counter() - start

        compare_with_baseline(experiments)

        assert len(experiments) == 23

        report = {
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "query_asset_id": asset_id,
            "query": QUERY,
            "cpu_threads": torch.get_num_threads(),
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "first_request_latency_ms": (warmup_response.total_latency_ms),
            "experiment_count": len(experiments),
            "elapsed_seconds": elapsed_seconds,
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

        print("\n" + "=" * 60)
        print("INTEGRATION EXPERIMENT SUMMARY")
        print("=" * 60)

        print("Experiments:", len(experiments))
        print("Validation failures: 0")
        print(f"Elapsed: {elapsed_seconds:.4f} seconds")
        print("Report:", OUTPUT_PATH)

        print("\nAll integration experiments: PASSED")

    finally:
        manager.close()


if __name__ == "__main__":
    main()
