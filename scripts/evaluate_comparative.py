"""Compare retrieval and recommendation methods on verified AADB references."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from visual_asset_intelligence.evaluation.comparative import (
    CANDIDATE_K,
    CUTOFFS,
    RRF_K,
    WEIGHTS,
    opposite_profile_effects,
    paired_deltas,
    read_verified_json,
    summarize,
    validate_ranking,
)

MODEL_NAME = "scene-aware-vit"
MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)
EVALUATION_DB = "visual_asset_intelligence_evaluation"


def load_references(args):
    from visual_asset_intelligence.evaluation.ground_truth import load_ground_truth
    from visual_asset_intelligence.evaluation.profiles import build_evaluation_profiles
    from visual_asset_intelligence.evaluation.relevance import build_scene_relevance
    from visual_asset_intelligence.schemas.preferences import PreferenceProfile

    dataset = load_ground_truth(args.manifest)
    benchmark = read_verified_json(args.benchmark, "benchmark_sha256")
    relevance = read_verified_json(args.relevance, "relevance_sha256")
    profile_report = read_verified_json(args.profiles, "profiles_sha256")
    if (
        benchmark["benchmark_version"] != "1.0"
        or relevance["version"] != "1.0"
        or profile_report["version"] != "1.0"
        or relevance["reference_type"] != "scene_proxy"
        or profile_report["profile_type"] != "synthetic"
    ):
        raise ValueError("Unexpected evaluation reference schema")

    if (
        benchmark["manifest_sha256"] != dataset.manifest_sha256
        or relevance["manifest_sha256"] != dataset.manifest_sha256
        or relevance["benchmark_sha256"] != benchmark["benchmark_sha256"]
    ):
        raise ValueError("Reference provenance mismatch")

    queries = benchmark["queries"]
    query_ids = [query["query_id"] for query in queries]
    if (
        len(queries) != benchmark["query_count"]
        or len(queries) != relevance["query_count"]
        or len(set(query_ids)) != len(query_ids)
        or set(query_ids) != set(relevance["judgments"])
    ):
        raise ValueError("Inconsistent benchmark query IDs")

    counts = Counter(query["modality"] for query in queries)
    if counts != {"visual": 30, "text": 20, "hybrid": 30}:
        raise ValueError(f"Unexpected benchmark composition: {counts}")

    for query in queries:
        modality = query["modality"]
        asset_id = query["asset_id"]
        target = query["target_scene"]
        if query["reference_type"] != "scene_proxy":
            raise ValueError("Invalid query reference type")
        if modality in {"visual", "hybrid"}:
            record = dataset.records[asset_id]
            if (
                record.scene_label != target
                or record.scene_label_source != "cadb_match"
                or query["exclude_self"] is not True
            ):
                raise ValueError("Invalid visual reference")
        elif asset_id is not None or query["exclude_self"] is not False:
            raise ValueError("Invalid text reference")
        if modality in {"text", "hybrid"}:
            if (
                not isinstance(query["query_text"], str)
                or not query["query_text"].strip()
            ):
                raise ValueError("Missing query text")

        expected = build_scene_relevance(
            dataset, target, asset_id, query["exclude_self"]
        )
        saved = relevance["judgments"][query["query_id"]]
        if (
            saved["target_scene"] != target
            or saved["modality"] != modality
            or saved["eligible_count"] != expected.eligible_count
            or saved["relevant_count"] != expected.relevant_count
            or saved["relevance"] != expected.relevance
            or expected.relevant_count == 0
            or expected.eligible_count < CANDIDATE_K
        ):
            raise ValueError(f"Invalid relevance: {query['query_id']}")

    profiles = {
        key: PreferenceProfile.model_validate(value)
        for key, value in profile_report["profiles"].items()
    }
    expected_profiles = {
        f"{group}-{direction}"
        for group in ("color", "content", "composition")
        for direction in ("high", "low")
    }
    if set(profiles) != expected_profiles or profile_report["profile_count"] != 6:
        raise ValueError("Incorrect synthetic profile set")

    if profiles != build_evaluation_profiles():
        raise ValueError("Synthetic profile definitions differ from benchmark design")

    provenance = {
        "manifest_sha256": dataset.manifest_sha256,
        "benchmark_sha256": benchmark["benchmark_sha256"],
        "relevance_sha256": relevance["relevance_sha256"],
        "profiles_sha256": profile_report["profiles_sha256"],
    }
    return dataset, queries, relevance["judgments"], profiles, provenance


def load_predictions(dataset):
    from sqlalchemy import text

    from visual_asset_intelligence.database.repositories.aesthetic_repository import (
        AestheticRepository,
    )
    from visual_asset_intelligence.database.session import create_session, get_engine

    with get_engine().connect() as connection:
        database = connection.execute(text("SELECT current_database()")).scalar()
        if database != EVALUATION_DB:
            raise RuntimeError(f"Refusing unexpected database: {database}")
        ids = set(connection.execute(text("SELECT asset_id FROM assets")).scalars())
        if ids != dataset.asset_ids:
            raise ValueError("Database assets do not match manifest")
        versions = connection.execute(
            text(
                "SELECT model_name, model_version, count(*) "
                "FROM aesthetic_predictions GROUP BY model_name, model_version"
            )
        ).all()
        if [tuple(row) for row in versions] != [(MODEL_NAME, MODEL_VERSION, len(ids))]:
            raise ValueError("Unexpected prediction model/version/count")

    predictions = {}
    attributes = {}
    with create_session() as session:
        records = AestheticRepository(session).get_latest_batch(
            sorted(dataset.asset_ids),
            MODEL_NAME,
            MODEL_VERSION,
            include_attributes=True,
        )
        if set(records) != dataset.asset_ids:
            raise ValueError("Incomplete aesthetic prediction coverage")
        for asset_id, record in records.items():
            values = {item.attribute_name: item.score for item in record.attributes}
            if (
                len(record.attributes) != len(values)
                or set(values) != set(dataset.records[asset_id].attributes)
                or any(not math.isfinite(value) for value in values.values())
                or record.scene_label is None
                or not math.isfinite(record.overall_score)
            ):
                raise ValueError(f"Invalid prediction coverage: {asset_id}")
            predictions[asset_id] = (
                record.overall_score,
                record.scene_label,
                record.scene_confidence,
            )
            attributes[asset_id] = values
    return predictions, attributes


def load_diversity_vectors(directory, dataset):
    import numpy as np

    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    ids = [row["asset_id"] for row in metadata]
    if (
        set(ids) != dataset.asset_ids
        or len(ids) != len(dataset.asset_ids)
        or vectors.shape != (len(ids), 384)
        or vectors.dtype != np.float32
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
        or [row["vector_index"] for row in metadata] != list(range(len(ids)))
    ):
        raise ValueError("Invalid DINOv2 diversity embeddings")
    return {asset_id: vector for asset_id, vector in zip(ids, vectors, strict=True)}


def verify_collections(client, dataset):
    from visual_asset_intelligence.database.qdrant_store import (
        CLIP_COLLECTION,
        CLIP_MODEL,
        DEFAULT_COLLECTION,
        DEFAULT_MODEL,
    )

    for collection, model in (
        (DEFAULT_COLLECTION, DEFAULT_MODEL),
        (CLIP_COLLECTION, CLIP_MODEL),
    ):
        if not client.collection_exists(collection):
            raise RuntimeError(f"Missing collection: {collection}")
        ids = []
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=collection,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                if point.payload["model_name"] != model:
                    raise ValueError("Unexpected vector model")
                ids.append(point.payload["asset_id"])
            if offset is None:
                break
        validate_ranking(ids, dataset.asset_ids, len(dataset.asset_ids))


def rank_query(manager, query, relevance, predictions, attributes, profiles):
    """Retrieve once per modality, then apply every reranker to one fused pool."""
    from visual_asset_intelligence.database.qdrant_store import DEFAULT_MODEL
    from visual_asset_intelligence.recommendation.personalized_ranking import (
        rerank_personalized,
    )
    from visual_asset_intelligence.recommendation.policy_ranking import (
        rerank_with_policy,
    )
    from visual_asset_intelligence.recommendation.reranking import RankingCandidate
    from visual_asset_intelligence.retrieval.rank_fusion import (
        weighted_reciprocal_rank_fusion,
    )
    from visual_asset_intelligence.retrieval.semantic_search import SemanticSearchEngine
    from visual_asset_intelligence.retrieval.visual_search import VisualSearchEngine
    from visual_asset_intelligence.schemas.recommendation import RecommendationRequest
    from visual_asset_intelligence.schemas.semantic_search import TextSearchRequest

    allowed = sorted(relevance)
    exclude_id = query["asset_id"] if query["exclude_self"] else None
    visual = []
    semantic = []
    rankings = {}

    if query["modality"] in {"visual", "hybrid"}:
        visual = (
            VisualSearchEngine(manager.dinov2_store)
            .search_vector(
                vector=manager.dinov2_store.get_vector(query["asset_id"]),
                top_k=CANDIDATE_K,
                model_name=DEFAULT_MODEL,
                exclude_asset_id=exclude_id,
                allowed_asset_ids=allowed,
            )
            .results
        )
        ids = [item.asset_id for item in visual]
        validate_ranking(ids, relevance, CANDIDATE_K)
        rankings[("M1", "")] = ids[: max(CUTOFFS)]

    if query["modality"] in {"text", "hybrid"}:
        semantic = (
            SemanticSearchEngine(manager.clip_store, lock=manager.lock)
            .search(
                TextSearchRequest(query=query["query_text"], top_k=CANDIDATE_K),
                allowed_asset_ids=allowed,
                exclude_asset_id=exclude_id,
            )
            .results
        )
        ids = [item.asset_id for item in semantic]
        validate_ranking(ids, relevance, CANDIDATE_K)
        rankings[("M2", "")] = ids[: max(CUTOFFS)]

    if query["modality"] != "hybrid":
        return rankings, []

    fused = weighted_reciprocal_rank_fusion(
        visual, semantic, visual_weight=0.5, semantic_weight=0.5, rrf_k=RRF_K
    )[:CANDIDATE_K]
    pool = [item.asset_id for item in fused]
    validate_ranking(pool, relevance, CANDIDATE_K)
    rankings[("M3", "")] = pool[: max(CUTOFFS)]
    candidates = []
    for rank, item in enumerate(fused, 1):
        score, scene, confidence = predictions[item.asset_id]
        candidates.append(
            RankingCandidate(
                asset_id=item.asset_id,
                filename=item.filename,
                retrieval_rank=rank,
                fusion_score=item.fusion_score,
                overall_score=score,
                scene_label=scene,
                scene_confidence=confidence,
            )
        )

    for method, weights in WEIGHTS.items():
        personalized = weights[3] > 0
        variants = profiles.items() if personalized else [("", None)]
        for profile_id, profile in variants:
            request = RecommendationRequest.model_validate(
                {
                    "retrieval": {
                        "asset_id": query["asset_id"],
                        "query": query["query_text"],
                        "top_k": CANDIDATE_K,
                        "candidate_k": CANDIDATE_K,
                        "visual_weight": 0.5,
                        "semantic_weight": 0.5,
                        "rrf_k": RRF_K,
                        "exclude_self": True,
                    },
                    "top_k": max(CUTOFFS),
                    "target_scene": query["target_scene"],
                    "context_matching_mode": "exact",
                    "aesthetic_model_name": MODEL_NAME,
                    "aesthetic_model_version": MODEL_VERSION,
                    "weights": dict(
                        zip(
                            ("retrieval", "aesthetic", "context", "preference"),
                            weights,
                            strict=True,
                        )
                    ),
                    "missing_prediction_policy": "exclude",
                    "preference_missing_policy": "strict",
                    "preference_profile": profile,
                }
            )
            if personalized:
                outcome = rerank_personalized(
                    candidates,
                    attribute_scores=attributes,
                    profile=profile,
                    request=request,
                    rrf_k=RRF_K,
                )
                if outcome.excluded_count:
                    raise ValueError("Unexpected personalized candidate exclusion")
            else:
                outcome = rerank_with_policy(
                    candidates,
                    weights=request.weights,
                    top_k=request.top_k,
                    rrf_k=RRF_K,
                    target_scene=request.target_scene,
                    context_matching_mode=request.context_matching_mode,
                    policy=request.missing_prediction_policy,
                )
                if outcome.excluded:
                    raise ValueError("Unexpected candidate exclusion")
            ids = [item.candidate.asset_id for item in outcome.results]
            validate_ranking(ids, set(pool), max(CUTOFFS))
            rankings[(method, profile_id)] = ids
    return rankings, pool


def measure(query, relevance, rankings, dataset, vectors, profiles):
    import numpy as np

    from visual_asset_intelligence.evaluation.diversity_metrics import (
        calculate_intra_list_diversity,
        calculate_top_k_overlap,
    )
    from visual_asset_intelligence.evaluation.preference_metrics import (
        calculate_preference_metrics,
    )
    from visual_asset_intelligence.evaluation.recommendation_metrics import (
        calculate_recommendation_quality,
    )
    from visual_asset_intelligence.evaluation.retrieval_metrics import (
        calculate_retrieval_metrics,
    )

    paired = query["modality"] == "hybrid"
    cohort = "paired_hybrid" if paired else f"native_{query['modality']}"
    rows = []
    for (method, profile_id), ids in rankings.items():
        validate_ranking(ids, relevance, max(CUTOFFS))
        for k in CUTOFFS:
            retrieval = calculate_retrieval_metrics(ids, relevance, k)
            quality = calculate_recommendation_quality(
                ids, dataset, k, query["target_scene"]
            )
            metrics = {
                "precision": retrieval.precision,
                "recall": retrieval.recall,
                "ndcg": retrieval.ndcg,
                "mrr": retrieval.mrr,
                "hit_rate": retrieval.hit_rate,
                "mean_aesthetic": quality.mean_aesthetic,
                "scene_match": quality.scene_match,
                "diversity": calculate_intra_list_diversity(
                    np.stack([vectors[asset_id] for asset_id in ids[:k]])
                ),
                "overlap_with_M3": (
                    calculate_top_k_overlap(ids, rankings[("M3", "")], k)
                    if paired
                    else None
                ),
            }
            base = {
                "query_id": query["query_id"],
                "scene": query["target_scene"],
                "cohort": cohort,
                "method": method,
                "k": k,
            }
            if not profile_id:
                rows.append({**base, "profile": "", "metrics": metrics})
            if paired:
                keys = [profile_id] if profile_id else sorted(profiles)
                for key in keys:
                    preference = calculate_preference_metrics(
                        ids, dataset, profiles[key], k
                    )
                    rows.append(
                        {
                            **base,
                            "profile": key,
                            "metrics": {
                                **metrics,
                                "preference_match": preference.mean_preference_match,
                            },
                        }
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--relevance", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--dinov2-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")

    import torch
    from qdrant_client import QdrantClient

    from visual_asset_intelligence.database.vector_store_manager import (
        VectorStoreManager,
    )

    torch.set_num_threads(args.threads)
    dataset, queries, judgments, profiles, provenance = load_references(args)
    predictions, attributes = load_predictions(dataset)
    vectors = load_diversity_vectors(args.dinov2_dir, dataset)
    if not args.storage.is_dir():
        raise ValueError("Evaluation vector storage does not exist")
    print(f"Verified {len(dataset.records)} assets and {len(queries)} queries")

    rows = []
    details = []
    client = QdrantClient(path=str(args.storage))
    try:
        verify_collections(client, dataset)
        manager = VectorStoreManager(client=client)
        for query in queries:
            relevance = judgments[query["query_id"]]["relevance"]
            rankings, pool = rank_query(
                manager, query, relevance, predictions, attributes, profiles
            )
            rows.extend(measure(query, relevance, rankings, dataset, vectors, profiles))
            details.append(
                {
                    "query_id": query["query_id"],
                    "modality": query["modality"],
                    "target_scene": query["target_scene"],
                    "fused_pool": pool,
                    "fused_candidate_recall": (
                        sum(relevance[asset_id] for asset_id in pool)
                        / sum(relevance.values())
                        if pool
                        else None
                    ),
                    "rankings": [
                        {"method": method, "profile": profile, "asset_ids": ids}
                        for (method, profile), ids in rankings.items()
                    ],
                }
            )
            print(f"[{len(details):02d}/{len(queries)}] {query['query_id']}: PASSED")
        manager.close()
    finally:
        client.close()

    summary = summarize(rows)
    report = {
        "status": "passed",
        "provenance": provenance,
        "database": EVALUATION_DB,
        "aesthetic_model": MODEL_NAME,
        "aesthetic_model_version": MODEL_VERSION,
        "query_counts": dict(Counter(query["modality"] for query in queries)),
        "reference_type": "scene_proxy",
        "preference_reference_type": "synthetic_profiles_on_aadb_annotations",
        "candidate_k": CANDIDATE_K,
        "rrf_k": RRF_K,
        "fusion_weights": {"visual": 0.5, "semantic": 0.5},
        "context_matching_mode": "exact",
        "weights": WEIGHTS,
        "cutoffs": CUTOFFS,
        "query_rankings": details,
        "per_query_metrics": rows,
        "summary": summary,
        "paired_deltas": paired_deltas(rows),
        "opposite_profile_effects": opposite_profile_effects(rows),
        "summary_without_other_queries": summarize(rows, exclude_other=True),
        "paired_deltas_without_other_queries": paired_deltas(rows, exclude_other=True),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("\nPAIRED HYBRID RESULTS @5")
    for row in summary:
        if row["cohort"] == "paired_hybrid" and row["k"] == 5:
            if row["profile"] and row["method"] not in {"M6"}:
                continue
            metrics = row["metrics"]
            preference = metrics.get("preference_match")
            pref_text = f"{preference:.4f}" if preference is not None else "N/A"
            print(
                f"{row['method']:18} {row['profile']:17} "
                f"NDCG={metrics['ndcg']:.4f} "
                f"P={metrics['precision']:.4f} "
                f"Aesthetic={metrics['mean_aesthetic']:.4f} "
                f"Preference={pref_text}"
            )
    print(f"Report: {args.output}")
    print("COMPARATIVE EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
