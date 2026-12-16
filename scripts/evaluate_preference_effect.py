"""Evaluate the effect of user preferences under fixed ranking weights."""

import json
import math
from pathlib import Path
from statistics import mean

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

MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)

OUTPUT_PATH = Path("outputs/preference_effect_evaluation.json")

QUERIES = [
    "A beautiful mountain landscape",
    "A photograph of an animal",
    "Modern architectural photography",
    "A portrait of a person",
    "Beautiful plants and flowers",
]

ATTRIBUTE_GROUPS = {
    "color": ["ColorHarmony", "VividColor"],
    "content": ["Content", "Object"],
    "composition": [
        "BalancingElements",
        "RuleOfThirds",
        "Symmetry",
    ],
}

WEIGHTS = {
    "retrieval": 0.45,
    "aesthetic": 0.20,
    "context": 0.0,
    "preference": 0.35,
}


def make_request(query, attributes, target):
    """Build requests with identical weights and opposite preferences."""

    return RecommendationRequest.model_validate(
        {
            "retrieval": {
                "query": query,
                "top_k": 20,
                "candidate_k": 20,
            },
            "top_k": 20,
            "aesthetic_model_version": MODEL_VERSION,
            "weights": WEIGHTS,
            "preference_profile": {
                "name": f"Target {target}",
                "preferences": [
                    {
                        "attribute_name": attribute,
                        "target": target,
                        "importance": 1.0,
                    }
                    for attribute in attributes
                ],
            },
            "preference_missing_policy": "strict",
        }
    )


def mean_attribute_score(results, attributes, k=5):
    """Calculate mean normalized requested attribute scores."""

    scores = []

    for result in results[:k]:
        match = result.preference_match

        assert match is not None
        assert match.coverage == 1.0

        for attribute in match.matches:
            if attribute.attribute_name in attributes:
                assert attribute.normalized_score is not None
                scores.append(attribute.normalized_score)

    return mean(scores)


def evaluate_pair(engine, query, group, attributes):
    """Compare opposing profiles while holding all other inputs fixed."""

    high = engine.recommend(make_request(query, attributes, 1.0))

    low = engine.recommend(make_request(query, attributes, 0.0))

    assert high.count == low.count == 20
    assert high.candidates_without_predictions == 0
    assert low.candidates_without_predictions == 0

    high_by_id = {item.asset_id: item for item in high.results}

    low_by_id = {item.asset_id: item for item in low.results}

    assert high_by_id.keys() == low_by_id.keys()

    for asset_id, high_item in high_by_id.items():
        low_item = low_by_id[asset_id]

        assert high_item.effective_weights == low_item.effective_weights

        assert math.isclose(
            high_item.components.retrieval,
            low_item.components.retrieval,
            abs_tol=1e-8,
        )

        assert math.isclose(
            high_item.components.aesthetic,
            low_item.components.aesthetic,
            abs_tol=1e-8,
        )

        assert math.isclose(
            high_item.preference_match.score + low_item.preference_match.score,
            1.0,
            abs_tol=1e-8,
        )

    high_mean = mean_attribute_score(
        high.results,
        attributes,
    )

    low_mean = mean_attribute_score(
        low.results,
        attributes,
    )

    high_ids = [item.asset_id for item in high.results[:5]]

    low_ids = [item.asset_id for item in low.results[:5]]

    overlap = len(set(high_ids) & set(low_ids)) / 5

    difference = high_mean - low_mean

    return {
        "query": query,
        "attribute_group": group,
        "attributes": attributes,
        "high_target_mean": high_mean,
        "low_target_mean": low_mean,
        "attribute_difference": difference,
        "top_5_overlap": overlap,
        "ranking_changed": high_ids != low_ids,
        "directionally_consistent": difference >= -1e-8,
        "high_target_top_5": [item.filename for item in high.results[:5]],
        "low_target_top_5": [item.filename for item in low.results[:5]],
    }


def main():
    """Run controlled preference experiments."""

    manager = VectorStoreManager()

    try:
        engine = RecommendationEngine(HybridSearchEngine(manager))

        experiments = []

        for query in QUERIES:
            for group, attributes in ATTRIBUTE_GROUPS.items():
                result = evaluate_pair(
                    engine,
                    query,
                    group,
                    attributes,
                )

                experiments.append(result)

                print(
                    f"{group:12s} | "
                    f"High={result['high_target_mean']:.4f} | "
                    f"Low={result['low_target_mean']:.4f} | "
                    f"Delta={result['attribute_difference']:+.4f} | "
                    f"Overlap={result['top_5_overlap']:.0%}"
                )

        summary = {
            "experiments": len(experiments),
            "recommendation_requests": 2 * len(experiments),
            "directionally_consistent": sum(
                item["directionally_consistent"] for item in experiments
            ),
            "rankings_changed": sum(item["ranking_changed"] for item in experiments),
            "mean_attribute_difference": mean(
                item["attribute_difference"] for item in experiments
            ),
            "mean_top_5_overlap": mean(item["top_5_overlap"] for item in experiments),
            "fixed_weights": WEIGHTS,
        }

        report = {
            "summary": summary,
            "experiments": experiments,
        }

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        OUTPUT_PATH.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("\nEVALUATION SUMMARY")
        print(json.dumps(summary, indent=2))
        print(f"\nReport saved: {OUTPUT_PATH}")

    finally:
        manager.close()


if __name__ == "__main__":
    main()
