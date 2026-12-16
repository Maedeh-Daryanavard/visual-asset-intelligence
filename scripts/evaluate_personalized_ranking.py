"""Evaluate personalized recommendations using indexed images."""

import json
import math
from pathlib import Path

from visual_asset_intelligence.core.config import get_settings
from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.recommendation.engine import (
    RecommendationEngine,
)
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.preferences import (
    AttributePreference,
    PreferenceProfile,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
)

MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)

QUERY = "A beautiful mountain landscape"

ASSET_ID = "f8c9e7a16f5f905672ea24b4f50bebeb50bc22354cf1af224037c6cbfd72cc66"

OUTPUT_PATH = Path("outputs/personalized_ranking_evaluation.json")


def make_profile(name, attributes):
    """Build a synthetic evaluation profile."""

    return PreferenceProfile(
        name=name,
        preferences=[
            AttributePreference(
                attribute_name=attribute,
                target=target,
                importance=importance,
            )
            for attribute, target, importance in attributes
        ],
    )


def build_profiles():
    """Define controlled preference scenarios."""

    return {
        "baseline": None,
        "color_focused": make_profile(
            "Color-focused",
            [
                ("ColorHarmony", 1.0, 1.0),
                ("VividColor", 1.0, 0.8),
            ],
        ),
        "muted_color": make_profile(
            "Muted-color",
            [
                ("ColorHarmony", 0.0, 1.0),
                ("VividColor", 0.0, 0.8),
            ],
        ),
        "content_focused": make_profile(
            "Content-focused",
            [
                ("Content", 1.0, 1.0),
                ("Object", 1.0, 1.0),
            ],
        ),
        "composition_focused": make_profile(
            "Composition-focused",
            [
                ("BalancingElements", 1.0, 1.0),
                ("RuleOfThirds", 1.0, 0.8),
                ("Symmetry", 1.0, 0.5),
            ],
        ),
    }


def build_request(profile):
    """Keep retrieval conditions fixed across profiles."""

    return RecommendationRequest(
        retrieval={
            "asset_id": ASSET_ID,
            "query": QUERY,
            "top_k": 20,
            "candidate_k": 20,
            "exclude_self": True,
        },
        top_k=5,
        target_scene="landscape",
        aesthetic_model_version=MODEL_VERSION,
        preference_profile=profile,
        preference_missing_policy="strict",
        missing_prediction_policy="retrieval_only",
    )


def validate_response(response, profile):
    """Validate ranking and explanation consistency."""

    assert response.candidate_count == 19
    assert response.candidates_with_predictions == 19
    assert response.candidates_without_predictions == 0
    assert response.excluded_candidates == 0
    assert response.count == 5

    assert response.personalization_active == (profile is not None)

    scores = [item.recommendation_score for item in response.results]

    assert scores == sorted(scores, reverse=True)

    ids = [item.asset_id for item in response.results]

    assert len(ids) == len(set(ids))
    assert ASSET_ID not in ids

    for rank, item in enumerate(
        response.results,
        start=1,
    ):
        assert item.rank == rank

        total = math.fsum(item.contributions.model_dump().values())

        assert math.isclose(
            total,
            item.recommendation_score,
            abs_tol=1e-8,
        )

        effective_weight_sum = math.fsum(item.effective_weights.model_dump().values())

        assert math.isclose(
            effective_weight_sum,
            1.0,
            abs_tol=1e-8,
        )

        if profile is None:
            assert item.preference_match is None
            assert item.contributions.preference == 0.0
            continue

        match = item.preference_match

        assert match is not None
        assert match.coverage == 1.0
        assert match.score is not None
        assert not match.missing_attributes

        attribute_total = math.fsum(
            attribute.ranking_contribution for attribute in match.matches
        )

        assert math.isclose(
            attribute_total,
            item.contributions.preference,
            abs_tol=1e-8,
        )


def print_response(name, response):
    """Display recommendation results."""

    print("\n" + "=" * 95)
    print(f"PROFILE: {name}")
    print("=" * 95)

    print(
        f"Candidates: {response.candidate_count} | "
        f"Results: {response.count} | "
        f"Latency: {response.total_latency_ms:.2f} ms"
    )

    for item in response.results:
        preference = (
            item.preference_match.score if item.preference_match is not None else None
        )

        preference_text = f"{preference:.4f}" if preference is not None else "N/A"

        print(
            f"{item.rank:2d}. "
            f"{item.filename:15s} "
            f"score={item.recommendation_score:.4f} "
            f"retrieval_rank={item.retrieval_rank:2d} "
            f"preference={preference_text:>7s} "
            f"scene={item.scene_label}"
        )


def main():
    """Run controlled personalization experiments."""

    settings = get_settings()

    assert settings.db_name == ("visual_asset_intelligence"), (
        "Use the main evaluation database."
    )

    manager = VectorStoreManager()

    try:
        hybrid_engine = HybridSearchEngine(manager)
        engine = RecommendationEngine(hybrid_engine)

        profiles = build_profiles()
        responses = {}

        print("Warming up recommendation engine...")

        engine.recommend(build_request(None))

        for name, profile in profiles.items():
            request = build_request(profile)

            response = engine.recommend(request)

            validate_response(
                response,
                profile,
            )

            responses[name] = response

            print_response(name, response)

        baseline_ids = [item.asset_id for item in responses["baseline"].results]

        comparisons = {}

        print("\nRANKING COMPARISON")
        print("-" * 75)

        for name, response in responses.items():
            ids = [item.asset_id for item in response.results]

            overlap = len(set(ids) & set(baseline_ids))

            comparison = {
                "top_k_overlap": overlap,
                "top_k_overlap_ratio": overlap / 5,
                "ordered_ranking_changed": (ids != baseline_ids),
                "top_1_changed": (ids[0] != baseline_ids[0]),
            }

            comparisons[name] = comparison

            print(f"{name:25s} overlap={overlap}/5 changed={ids != baseline_ids}")

        report = {
            "query": QUERY,
            "query_asset_id": ASSET_ID,
            "model_version": MODEL_VERSION,
            "synthetic_profiles": True,
            "comparisons": comparisons,
            "experiments": {
                name: response.model_dump(mode="json")
                for name, response in responses.items()
            },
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

        print("\nALL VALIDATION CHECKS PASSED")
        print(f"Report saved: {OUTPUT_PATH}")

    finally:
        manager.close()


if __name__ == "__main__":
    main()
