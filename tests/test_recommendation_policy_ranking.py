"""Tests for policy-aware recommendation ranking."""

import pytest

from visual_asset_intelligence.recommendation.policy_ranking import (
    rerank_with_policy,
    score_candidate_with_policy,
)
from visual_asset_intelligence.recommendation.reranking import (
    RankingCandidate,
    rerank_candidates,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationWeights,
)


def make_candidate(**overrides):
    values = {
        "asset_id": "a" * 64,
        "filename": "image.jpg",
        "retrieval_rank": 1,
        "fusion_score": 0.9 / 61,
        "overall_score": 0.8,
        "scene_label": "landscape",
        "scene_confidence": 0.85,
    }

    values.update(overrides)

    return RankingCandidate(**values)


def score(candidate, **overrides):
    arguments = {
        "weights": RecommendationWeights(),
        "target_scene": "landscape",
        "policy": "redistribute",
    }

    arguments.update(overrides)

    return score_candidate_with_policy(
        candidate,
        **arguments,
    )


def test_complete_candidate():
    outcome = score(make_candidate())

    assert not outcome.decision.excluded
    assert outcome.ranked.final_score == pytest.approx(0.89)


def test_missing_aesthetic_score():
    outcome = score(make_candidate(overall_score=None))

    assert not outcome.decision.excluded
    assert outcome.ranked.aesthetic_score is None
    assert outcome.ranked.aesthetic_contribution == 0.0
    assert outcome.ranked.final_score == pytest.approx(0.92)


def test_missing_scene():
    outcome = score(make_candidate(scene_label=None))

    expected = (0.6 * 0.9 + 0.25 * 0.8) / 0.85

    assert outcome.ranked.context_score is None
    assert outcome.ranked.final_score == pytest.approx(expected)


def test_all_predictions_missing():
    outcome = score(
        make_candidate(
            overall_score=None,
            scene_label=None,
            scene_confidence=None,
        )
    )

    assert outcome.ranked.final_score == pytest.approx(0.9)
    assert outcome.ranked.effective_weights.retrieval == 1.0


def test_missing_confidence():
    outcome = score(
        make_candidate(scene_confidence=None),
        context_matching_mode="confidence_weighted",
    )

    assert outcome.ranked.context_score is None
    assert outcome.decision.missing_components == ("context",)


def test_exact_without_confidence():
    outcome = score(make_candidate(scene_confidence=None))

    assert outcome.decision.missing_components == ()
    assert outcome.ranked.context_score == 1.0


def test_scene_mismatch_is_not_missing():
    outcome = score(
        make_candidate(
            scene_label="animal",
            scene_confidence=None,
        ),
        context_matching_mode="confidence_weighted",
    )

    assert outcome.ranked.context_score == 0.0
    assert outcome.decision.missing_components == ()


def test_zero_aesthetic_is_not_missing():
    outcome = score(make_candidate(overall_score=0.0))

    assert outcome.decision.missing_components == ()
    assert outcome.ranked.aesthetic_score == 0.0


def test_excluded_candidate():
    outcome = score(
        make_candidate(overall_score=None),
        policy="exclude",
    )

    assert outcome.decision.excluded
    assert outcome.ranked is None


def test_mixed_candidate_pool():
    candidates = [
        make_candidate(asset_id="a" * 64),
        make_candidate(
            asset_id="b" * 64,
            overall_score=None,
        ),
        make_candidate(
            asset_id="c" * 64,
            scene_label=None,
        ),
    ]

    result = rerank_with_policy(
        candidates,
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    assert result.candidate_count == 3
    assert len(result.results) == 3
    assert len(result.excluded) == 0
    assert result.missing_prediction_count == 2
    assert result.redistributed_count == 2


def test_exclusion_policy_mixed_pool():
    candidates = [
        make_candidate(asset_id="a" * 64),
        make_candidate(
            asset_id="b" * 64,
            overall_score=None,
        ),
    ]

    result = rerank_with_policy(
        candidates,
        weights=RecommendationWeights(),
        target_scene="landscape",
        policy="exclude",
    )

    assert len(result.results) == 1
    assert len(result.excluded) == 1
    assert result.missing_prediction_count == 1
    assert result.redistributed_count == 0


def test_all_candidates_excluded():
    result = rerank_with_policy(
        [make_candidate(overall_score=None)],
        weights=RecommendationWeights(),
        policy="exclude",
    )

    assert result.results == []
    assert len(result.excluded) == 1


def test_empty_pool():
    result = rerank_with_policy(
        [],
        weights=RecommendationWeights(),
    )

    assert result.results == []
    assert result.excluded == []
    assert result.candidate_count == 0


def test_top_k_limit():
    candidates = [
        make_candidate(
            asset_id=f"{index:064x}",
            retrieval_rank=index + 1,
        )
        for index in range(10)
    ]

    result = rerank_with_policy(
        candidates,
        weights=RecommendationWeights(),
        top_k=3,
    )

    assert len(result.results) == 3
    assert result.candidate_count == 10


def test_duplicate_candidates():
    with pytest.raises(ValueError):
        rerank_with_policy(
            [make_candidate(), make_candidate()],
            weights=RecommendationWeights(),
        )


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5],
)
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        rerank_with_policy(
            [make_candidate()],
            weights=RecommendationWeights(),
            top_k=top_k,
        )


def test_complete_pool_preserves_original_ranking():
    candidates = [
        make_candidate(
            asset_id="a" * 64,
            overall_score=0.5,
        ),
        make_candidate(
            asset_id="b" * 64,
            overall_score=0.9,
        ),
    ]

    arguments = {
        "weights": RecommendationWeights(),
        "target_scene": "landscape",
    }

    original = rerank_candidates(
        candidates,
        **arguments,
    )

    result = rerank_with_policy(
        candidates,
        **arguments,
    )

    assert [item.ranked.candidate.asset_id for item in result.results] == [
        item.candidate.asset_id for item in original
    ]

    assert [item.ranked.final_score for item in result.results] == pytest.approx(
        [item.final_score for item in original]
    )


def test_invalid_policy_with_empty_pool():
    with pytest.raises(ValueError):
        rerank_with_policy(
            [],
            weights=RecommendationWeights(),
            policy="invalid",
        )
