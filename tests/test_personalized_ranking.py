"""Tests for personalized ranking and missing-data policies."""

import math

import pytest

from visual_asset_intelligence.recommendation.personalized_ranking import (
    rerank_personalized,
)
from visual_asset_intelligence.recommendation.reranking import (
    RankingCandidate,
)
from visual_asset_intelligence.schemas.preferences import (
    AttributePreference,
    PreferenceProfile,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
    RecommendationWeights,
)


def make_profile(target=1.0):
    return PreferenceProfile(
        name="Test profile",
        preferences=[
            AttributePreference(
                attribute_name="ColorHarmony",
                target=target,
            )
        ],
    )


def make_request(
    profile,
    policy="retrieval_only",
    **overrides,
):
    values = {
        "retrieval": {
            "query": "beautiful image",
            "top_k": 20,
            "candidate_k": 20,
        },
        "top_k": 2,
        "aesthetic_model_version": "test-version",
        "target_scene": "landscape",
        "preference_profile": profile,
        "missing_prediction_policy": policy,
    }

    values.update(overrides)

    return RecommendationRequest(**values)


def make_candidates():
    return [
        RankingCandidate(
            asset_id="a" * 64,
            filename="a.jpg",
            retrieval_rank=1,
            fusion_score=1 / 61,
            overall_score=0.7,
            scene_label="landscape",
            scene_confidence=0.9,
        ),
        RankingCandidate(
            asset_id="b" * 64,
            filename="b.jpg",
            retrieval_rank=2,
            fusion_score=1 / 62,
            overall_score=0.7,
            scene_label="landscape",
            scene_confidence=0.9,
        ),
    ]


def make_scores():
    return {
        "a" * 64: {
            "ColorHarmony": -1.0,
        },
        "b" * 64: {
            "ColorHarmony": 1.0,
        },
    }


def run_ranking(
    target=1.0,
    policy="retrieval_only",
    scores=None,
    **overrides,
):
    profile = make_profile(target)

    return rerank_personalized(
        make_candidates(),
        attribute_scores=(make_scores() if scores is None else scores),
        profile=profile,
        request=make_request(
            profile,
            policy,
            **overrides,
        ),
        rrf_k=60,
    )


def test_high_target_changes_ranking():
    result = run_ranking(target=1.0)

    assert result.results[0].candidate.filename == "b.jpg"


def test_low_target_changes_ranking():
    result = run_ranking(target=0.0)

    assert result.results[0].candidate.filename == "a.jpg"


def test_preference_contribution():
    result = run_ranking()

    best = result.results[0]

    assert best.components.preference == 1.0

    assert best.contributions.preference == pytest.approx(0.20)


def test_total_contribution_consistency():
    result = run_ranking()

    for item in result.results:
        total = math.fsum(item.contributions.model_dump().values())

        assert total == pytest.approx(item.final_score)


def test_attribute_contribution_consistency():
    result = run_ranking()

    for item in result.results:
        total = math.fsum(
            match.ranking_contribution for match in item.preference_match.matches
        )

        assert total == pytest.approx(item.contributions.preference)


def test_missing_retrieval_only():
    result = run_ranking(
        scores={},
        policy="retrieval_only",
    )

    for item in result.results:
        assert item.effective_weights.retrieval == 1.0
        assert item.effective_weights.preference == 0.0
        assert item.components.preference is None


def test_missing_redistribute():
    result = run_ranking(
        scores={},
        policy="redistribute",
    )

    for item in result.results:
        assert item.effective_weights.preference == 0.0

        assert item.effective_weights.retrieval == (pytest.approx(0.45 / 0.8))


def test_missing_exclude():
    result = run_ranking(
        scores={},
        policy="exclude",
    )

    assert result.results == []
    assert result.excluded_count == 2


def test_partial_exclusion():
    result = run_ranking(
        scores={
            "b" * 64: {
                "ColorHarmony": 1.0,
            },
        },
        policy="exclude",
    )

    assert result.excluded_count == 1
    assert len(result.results) == 1


def test_preference_only_ranking():
    result = run_ranking(
        weights=RecommendationWeights(
            retrieval=0.0,
            aesthetic=0.0,
            context=0.0,
            preference=1.0,
        )
    )

    assert result.results[0].final_score == 1.0
    assert result.results[1].final_score == 0.0


def test_preference_only_missing():
    result = run_ranking(
        scores={},
        policy="redistribute",
        weights=RecommendationWeights(
            retrieval=0.0,
            aesthetic=0.0,
            context=0.0,
            preference=1.0,
        ),
    )

    assert result.excluded_count == 2


def test_no_context():
    result = run_ranking(
        target_scene=None,
    )

    for item in result.results:
        assert item.effective_weights.context == 0.0

        assert item.effective_weights.preference == (pytest.approx(0.20 / 0.85))


def test_top_k_after_personalization():
    result = run_ranking(top_k=1)

    assert len(result.results) == 1
    assert result.candidate_count == 2
    assert result.results[0].candidate.filename == "b.jpg"


def test_deterministic_ranking():
    assert run_ranking() == run_ranking()


def test_empty_candidates():
    profile = make_profile()

    result = rerank_personalized(
        [],
        attribute_scores={},
        profile=profile,
        request=make_request(profile),
        rrf_k=60,
    )

    assert result.results == []
    assert result.excluded_count == 0
    assert result.candidate_count == 0
