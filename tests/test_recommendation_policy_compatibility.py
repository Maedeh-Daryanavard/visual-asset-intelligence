"""Tests for public and internal missing prediction policies."""

import pytest

from visual_asset_intelligence.recommendation.explanations import (
    explain_ranking,
)
from visual_asset_intelligence.recommendation.missing import (
    resolve_missing_predictions,
)
from visual_asset_intelligence.recommendation.policy_ranking import (
    rerank_with_policy,
    score_candidate_with_policy,
)
from visual_asset_intelligence.recommendation.reranking import (
    RankingCandidate,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
    RecommendationWeights,
)


def make_candidate(**overrides):
    values = {
        "asset_id": "a" * 64,
        "filename": "image.jpg",
        "retrieval_rank": 1,
        "fusion_score": 0.9 / 61,
        "overall_score": None,
        "scene_label": "landscape",
        "scene_confidence": 0.85,
    }

    values.update(overrides)

    return RankingCandidate(**values)


@pytest.mark.parametrize(
    "policy",
    ["retrieval_only", "redistribute", "exclude"],
)
def test_schema_accepts_all_policies(policy):
    request = RecommendationRequest(
        retrieval={
            "query": "mountain landscape",
            "top_k": 20,
            "candidate_k": 20,
        },
        aesthetic_model_version="test-version",
        missing_prediction_policy=policy,
    )

    assert request.missing_prediction_policy == policy


def test_retrieval_only_weights():
    decision = resolve_missing_predictions(
        RecommendationWeights(),
        aesthetic_available=False,
        context_available=True,
        context_active=True,
        policy="retrieval_only",
    )

    assert not decision.excluded
    assert decision.missing_components == ("aesthetic",)
    assert decision.reason == "retrieval_only_fallback"

    assert decision.effective_weights == RecommendationWeights(
        retrieval=1,
        aesthetic=0,
        context=0,
    )


def test_retrieval_only_score():
    outcome = score_candidate_with_policy(
        make_candidate(),
        weights=RecommendationWeights(),
        target_scene="landscape",
        policy="retrieval_only",
    )

    assert outcome.ranked is not None
    assert outcome.ranked.final_score == pytest.approx(0.9)


def test_redistribute_score():
    outcome = score_candidate_with_policy(
        make_candidate(),
        weights=RecommendationWeights(),
        target_scene="landscape",
        policy="redistribute",
    )

    assert outcome.ranked is not None
    assert outcome.ranked.final_score == pytest.approx(0.92)


def test_exclude_score():
    outcome = score_candidate_with_policy(
        make_candidate(),
        weights=RecommendationWeights(),
        target_scene="landscape",
        policy="exclude",
    )

    assert outcome.decision.excluded
    assert outcome.ranked is None


def test_retrieval_fallback_disabled():
    decision = resolve_missing_predictions(
        RecommendationWeights(
            retrieval=0,
            aesthetic=0.5,
            context=0.5,
        ),
        aesthetic_available=False,
        context_available=True,
        context_active=True,
        policy="retrieval_only",
    )

    assert decision.excluded
    assert decision.reason == "retrieval_fallback_disabled"


def test_complete_prediction_preserves_weights():
    decision = resolve_missing_predictions(
        RecommendationWeights(),
        aesthetic_available=True,
        context_available=True,
        context_active=True,
        policy="retrieval_only",
    )

    assert not decision.excluded
    assert decision.reason is None
    assert decision.effective_weights == RecommendationWeights()


def test_retrieval_fallback_explanation():
    outcome = score_candidate_with_policy(
        make_candidate(),
        weights=RecommendationWeights(),
        target_scene="landscape",
        policy="retrieval_only",
    )

    explanation = explain_ranking(
        outcome,
        recommendation_rank=1,
        target_scene="landscape",
    )

    assert "fell back to retrieval only" in explanation.summary
    assert not explanation.weights_redistributed
    assert explanation.decision_reason == "retrieval_only_fallback"


def test_retrieval_only_reranking():
    result = rerank_with_policy(
        [make_candidate()],
        weights=RecommendationWeights(),
        target_scene="landscape",
        policy="retrieval_only",
    )

    assert len(result.results) == 1
    assert result.missing_prediction_count == 1
    assert result.redistributed_count == 0
    assert result.excluded == []
