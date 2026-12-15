"""Demonstrate recommendation reranking using real stored predictions."""

import argparse
import json
from pathlib import Path

import torch
from sqlalchemy import text

from visual_asset_intelligence.database.session import get_engine
from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.ingestion.hashing import calculate_sha256
from visual_asset_intelligence.recommendation.reranking import (
    RankingCandidate,
    rerank_candidates,
)
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationWeights,
)


def load_predictions(model_version):
    """Read the latest predictions for the selected model version."""
    query = text(
        """
        SELECT DISTINCT ON (asset_id)
            asset_id,
            overall_score,
            scene_label,
            scene_confidence
        FROM aesthetic_predictions
        WHERE model_name = :model_name
          AND model_version = :model_version
        ORDER BY
            asset_id,
            predicted_at DESC,
            id DESC
        """
    )

    engine = get_engine()

    assert engine.url.database == "visual_asset_intelligence"

    with engine.connect() as connection:
        connection.execute(text("SET TRANSACTION READ ONLY"))

        rows = (
            connection.execute(
                query,
                {
                    "model_name": "scene-aware-vit",
                    "model_version": model_version,
                },
            )
            .mappings()
            .all()
        )

    return {row["asset_id"]: dict(row) for row in rows}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="data/raw/images/1042.jpg",
    )

    parser.add_argument(
        "--query",
        default="A beautiful mountain landscape",
    )

    parser.add_argument(
        "--model-version",
        required=True,
    )

    parser.add_argument(
        "--target-scene",
        default="landscape",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--output",
        default="outputs/recommendation_reranking_demo.json",
    )

    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    predictions = load_predictions(args.model_version)

    print("Available predictions:", len(predictions))

    manager = VectorStoreManager()

    try:
        engine = HybridSearchEngine(manager)

        request = HybridSearchRequest(
            asset_id=calculate_sha256(args.image),
            query=args.query,
            top_k=20,
            candidate_k=20,
            visual_weight=0.5,
            semantic_weight=0.5,
            rrf_k=60,
            exclude_self=True,
        )

        response = engine.search(request)

    finally:
        manager.close()

    candidates = []

    for rank, result in enumerate(
        response.results,
        start=1,
    ):
        prediction = predictions.get(result.asset_id)

        if prediction is None:
            raise RuntimeError(f"Missing prediction: {result.filename}")

        candidates.append(
            RankingCandidate(
                asset_id=result.asset_id,
                filename=result.filename,
                retrieval_rank=rank,
                fusion_score=result.fusion_score,
                overall_score=prediction["overall_score"],
                scene_label=prediction["scene_label"],
                scene_confidence=prediction["scene_confidence"],
            )
        )

    print("Retrieved candidates:", len(candidates))

    scenarios = [
        (
            "retrieval_only",
            RecommendationWeights(
                retrieval=1,
                aesthetic=0,
                context=0,
            ),
            None,
            "exact",
        ),
        (
            "aesthetic_aware",
            RecommendationWeights(
                retrieval=0.7,
                aesthetic=0.3,
                context=0,
            ),
            None,
            "exact",
        ),
        (
            "context_aware_exact",
            RecommendationWeights(),
            args.target_scene,
            "exact",
        ),
        (
            "context_aware_confidence",
            RecommendationWeights(),
            args.target_scene,
            "confidence_weighted",
        ),
        (
            "aesthetic_dominant",
            RecommendationWeights(
                retrieval=0.3,
                aesthetic=0.6,
                context=0.1,
            ),
            args.target_scene,
            "exact",
        ),
        (
            "context_dominant",
            RecommendationWeights(
                retrieval=0.3,
                aesthetic=0.2,
                context=0.5,
            ),
            args.target_scene,
            "exact",
        ),
    ]

    report = {
        "query": args.query,
        "image": args.image,
        "model_version": args.model_version,
        "target_scene": args.target_scene,
        "candidate_count": len(candidates),
        "scenarios": [],
    }

    for name, weights, target, mode in scenarios:
        ranked = rerank_candidates(
            candidates,
            weights=weights,
            top_k=5,
            rrf_k=request.rrf_k,
            target_scene=target,
            context_matching_mode=mode,
        )

        print("\n" + "=" * 95)
        print(name.upper())
        print("=" * 95)

        print(
            f"{'New':>4s} "
            f"{'Old':>4s} "
            f"{'Filename':12s} "
            f"{'Scene':14s} "
            f"{'Retrieval':>10s} "
            f"{'Aesthetic':>10s} "
            f"{'Context':>10s} "
            f"{'Final':>10s}"
        )

        results = []

        for rank, item in enumerate(
            ranked,
            start=1,
        ):
            candidate = item.candidate

            context_text = (
                f"{item.context_score:.4f}" if item.context_score is not None else "N/A"
            )

            print(
                f"{rank:4d} "
                f"{candidate.retrieval_rank:4d} "
                f"{candidate.filename:12s} "
                f"{candidate.scene_label:14s} "
                f"{item.retrieval_score:10.4f} "
                f"{item.aesthetic_score:10.4f} "
                f"{context_text:>10s} "
                f"{item.final_score:10.4f}"
            )

            assert 0.0 <= item.final_score <= 1.0

            results.append(
                {
                    "asset_id": candidate.asset_id,
                    "filename": candidate.filename,
                    "retrieval_rank": candidate.retrieval_rank,
                    "recommendation_rank": rank,
                    "rank_improvement": (candidate.retrieval_rank - rank),
                    "scene": candidate.scene_label,
                    "scene_confidence": candidate.scene_confidence,
                    "retrieval_score": item.retrieval_score,
                    "aesthetic_score": item.aesthetic_score,
                    "context_score": item.context_score,
                    "final_score": item.final_score,
                    "effective_weights": (item.effective_weights.model_dump()),
                    "contributions": {
                        "retrieval": item.retrieval_contribution,
                        "aesthetic": item.aesthetic_contribution,
                        "context": item.context_contribution,
                    },
                }
            )

        report["scenarios"].append(
            {
                "name": name,
                "weights": weights.model_dump(),
                "target_scene": target,
                "context_matching_mode": mode,
                "results": results,
            }
        )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nReport saved:", output)
    print("Recommendation reranking demonstration: PASSED")


if __name__ == "__main__":
    main()
