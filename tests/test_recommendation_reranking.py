"""Tests for aesthetic-aware recommendation reranking."""

import math

import pytest

from visual_asset_intelligence.recommendation.reranking import (
    RankingCandidate,
    calculate_weighted_score,
    rerank_candidates,
    score_candidate,
    validate_unit_score,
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


def test_weighted_score():
    result = calculate_weighted_score(
        retrieval_score=0.9,
        aesthetic_score=0.8,
        context_score=1.0,
        weights=RecommendationWeights(),
    )

    assert result == pytest.approx((0.54, 0.20, 0.15, 0.89))


def test_score_candidate():
    result = score_candidate(
        make_candidate(),
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    assert result.retrieval_score == pytest.approx(0.9)
    assert result.aesthetic_score == pytest.approx(0.8)
    assert result.context_score == 1.0
    assert result.final_score == pytest.approx(0.89)


def test_confidence_weighted_context():
    result = score_candidate(
        make_candidate(),
        weights=RecommendationWeights(),
        target_scene="landscape",
        context_matching_mode="confidence_weighted",
    )

    assert result.context_score == pytest.approx(0.85)
    assert result.final_score == pytest.approx(0.8675)


def test_scene_mismatch():
    result = score_candidate(
        make_candidate(scene_label="animal"),
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    assert result.context_score == 0.0
    assert result.final_score == pytest.approx(0.74)


def test_without_target_scene():
    result = score_candidate(
        make_candidate(),
        weights=RecommendationWeights(),
    )

    assert result.context_score is None
    assert result.effective_weights.context == 0.0

    expected = (0.6 * 0.9 + 0.25 * 0.8) / 0.85

    assert result.final_score == pytest.approx(expected)


def test_retrieval_only():
    result = score_candidate(
        make_candidate(
            overall_score=None,
            scene_label=None,
            scene_confidence=None,
        ),
        weights=RecommendationWeights(
            retrieval=1,
            aesthetic=0,
            context=0,
        ),
    )

    assert result.final_score == pytest.approx(0.9)


def test_aesthetic_only():
    result = score_candidate(
        make_candidate(),
        weights=RecommendationWeights(
            retrieval=0,
            aesthetic=1,
            context=0,
        ),
    )

    assert result.final_score == pytest.approx(0.8)


def test_context_only():
    result = score_candidate(
        make_candidate(),
        weights=RecommendationWeights(
            retrieval=0,
            aesthetic=0,
            context=1,
        ),
        target_scene="landscape",
    )

    assert result.final_score == 1.0


def test_context_only_without_target():
    with pytest.raises(ValueError):
        score_candidate(
            make_candidate(),
            weights=RecommendationWeights(
                retrieval=0,
                aesthetic=0,
                context=1,
            ),
        )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (-0.1, 0.0),
        (0.0, 0.0),
        (0.7, 0.7),
        (1.0, 1.0),
        (1.2, 1.0),
    ],
)
def test_aesthetic_clipping(raw, expected):
    result = score_candidate(
        make_candidate(overall_score=raw),
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    assert result.aesthetic_score == expected
    assert result.candidate.overall_score == raw


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_normalized_scores(value):
    with pytest.raises(ValueError):
        validate_unit_score(value, "Score")


@pytest.mark.parametrize(
    "value",
    [0.0, 0.5, 1.0],
)
def test_valid_normalized_scores(value):
    assert validate_unit_score(value, "Score") == value


def test_unnormalized_weights_rejected():
    with pytest.raises(ValueError):
        calculate_weighted_score(
            0.9,
            0.8,
            1.0,
            RecommendationWeights(
                retrieval=0.8,
                aesthetic=0.6,
                context=0.4,
            ),
        )


def test_missing_aesthetic_rejected():
    with pytest.raises(ValueError):
        score_candidate(
            make_candidate(overall_score=None),
            weights=RecommendationWeights(),
            target_scene="landscape",
        )


def test_missing_context_rejected():
    with pytest.raises(ValueError):
        score_candidate(
            make_candidate(scene_label=None),
            weights=RecommendationWeights(),
            target_scene="landscape",
        )


def test_missing_confidence_rejected_in_weighted_mode():
    with pytest.raises(ValueError):
        score_candidate(
            make_candidate(scene_confidence=None),
            weights=RecommendationWeights(),
            target_scene="landscape",
            context_matching_mode="confidence_weighted",
        )


def test_zero_aesthetic_is_not_missing():
    result = score_candidate(
        make_candidate(overall_score=0.0),
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    assert result.aesthetic_score == 0.0
    assert result.aesthetic_contribution == 0.0


def test_contributions_sum_to_final_score():
    result = score_candidate(
        make_candidate(),
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    total = math.fsum(
        [
            result.retrieval_contribution,
            result.aesthetic_contribution,
            result.context_contribution,
        ]
    )

    assert result.final_score == pytest.approx(total)


def test_maximum_final_score():
    result = score_candidate(
        make_candidate(
            fusion_score=1 / 61,
            overall_score=1.0,
        ),
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    assert result.final_score == pytest.approx(1.0)


def test_minimum_final_score():
    result = score_candidate(
        make_candidate(
            fusion_score=0.0,
            overall_score=0.0,
            scene_label="animal",
        ),
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    assert result.final_score == 0.0


def test_invalid_retrieval_rank():
    with pytest.raises(ValueError):
        score_candidate(
            make_candidate(retrieval_rank=0),
            weights=RecommendationWeights(),
        )


def test_aesthetic_context_can_improve_rank():
    candidates = [
        make_candidate(
            asset_id="a" * 64,
            retrieval_rank=1,
            fusion_score=1 / 61,
            overall_score=0.3,
            scene_label="cityscape",
        ),
        make_candidate(
            asset_id="b" * 64,
            retrieval_rank=2,
            fusion_score=0.9 / 61,
            overall_score=0.9,
            scene_label="landscape",
        ),
    ]

    ranked = rerank_candidates(
        candidates,
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    assert ranked[0].candidate.asset_id == "b" * 64
    assert ranked[1].candidate.asset_id == "a" * 64


def test_retrieval_only_preserves_ranking():
    candidates = [
        make_candidate(
            asset_id="a" * 64,
            retrieval_rank=1,
            fusion_score=1 / 61,
            overall_score=0.2,
        ),
        make_candidate(
            asset_id="b" * 64,
            retrieval_rank=2,
            fusion_score=0.9 / 61,
            overall_score=0.9,
        ),
    ]

    ranked = rerank_candidates(
        candidates,
        weights=RecommendationWeights(
            retrieval=1,
            aesthetic=0,
            context=0,
        ),
    )

    assert ranked[0].candidate.asset_id == "a" * 64


def test_tie_break_by_retrieval_rank():
    candidates = [
        make_candidate(
            asset_id="a" * 64,
            retrieval_rank=2,
        ),
        make_candidate(
            asset_id="b" * 64,
            retrieval_rank=1,
        ),
    ]

    ranked = rerank_candidates(
        candidates,
        weights=RecommendationWeights(),
        target_scene="landscape",
    )

    assert ranked[0].candidate.asset_id == "b" * 64


def test_tie_break_by_asset_id():
    candidates = [
        make_candidate(asset_id="b" * 64),
        make_candidate(asset_id="a" * 64),
    ]

    ranked = rerank_candidates(
        candidates,
        weights=RecommendationWeights(),
    )

    assert ranked[0].candidate.asset_id == "a" * 64


def test_top_k_limit():
    candidates = [
        make_candidate(
            asset_id=f"{index:064x}",
            retrieval_rank=index + 1,
        )
        for index in range(10)
    ]

    ranked = rerank_candidates(
        candidates,
        weights=RecommendationWeights(),
        top_k=3,
    )

    assert len(ranked) == 3


def test_top_k_larger_than_pool():
    ranked = rerank_candidates(
        [make_candidate()],
        weights=RecommendationWeights(),
        top_k=5,
    )

    assert len(ranked) == 1


def test_empty_candidate_pool():
    assert (
        rerank_candidates(
            [],
            weights=RecommendationWeights(),
        )
        == []
    )


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5, True],
)
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        rerank_candidates(
            [make_candidate()],
            weights=RecommendationWeights(),
            top_k=top_k,
        )


def test_duplicate_candidates_rejected():
    with pytest.raises(ValueError):
        rerank_candidates(
            [make_candidate(), make_candidate()],
            weights=RecommendationWeights(),
        )


def test_input_order_preserved():
    candidates = [
        make_candidate(
            asset_id="a" * 64,
            retrieval_rank=2,
        ),
        make_candidate(
            asset_id="b" * 64,
            retrieval_rank=1,
        ),
    ]

    original = candidates.copy()

    rerank_candidates(
        candidates,
        weights=RecommendationWeights(),
    )

    assert candidates == original
