"""Unit tests for weighted reciprocal rank fusion."""

import pytest

from visual_asset_intelligence.retrieval.rank_fusion import (
    normalize_weights,
    weighted_reciprocal_rank_fusion,
)
from visual_asset_intelligence.schemas.retrieval import (
    SearchResult,
)


def make_result(
    asset_id: str,
    score: float = 0.8,
) -> SearchResult:
    return SearchResult(
        asset_id=asset_id,
        filename=f"{asset_id}.jpg",
        model_name="test-model",
        score=score,
    )


@pytest.fixture
def rankings():
    visual = [
        make_result("a", 0.95),
        make_result("b", 0.90),
        make_result("c", 0.85),
    ]

    semantic = [
        make_result("b", 0.35),
        make_result("c", 0.30),
        make_result("d", 0.25),
    ]

    return visual, semantic


def test_normalize_weights():
    visual, semantic = normalize_weights(0.8, 0.4)

    assert visual == pytest.approx(2 / 3)
    assert semantic == pytest.approx(1 / 3)


def test_weights_sum_to_one():
    visual, semantic = normalize_weights(0.7, 0.8)

    assert visual + semantic == pytest.approx(1.0)


@pytest.mark.parametrize(
    "weights",
    [
        (0.0, 0.0),
        (-0.1, 0.5),
        (0.5, -0.1),
        (float("nan"), 0.5),
        (0.5, float("inf")),
    ],
)
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        normalize_weights(*weights)


def test_combined_unique_candidates(rankings):
    visual, semantic = rankings

    results = weighted_reciprocal_rank_fusion(
        visual,
        semantic,
    )

    assert len(results) == 4

    assert {item.asset_id for item in results} == {"a", "b", "c", "d"}


def test_best_combined_result(rankings):
    visual, semantic = rankings

    results = weighted_reciprocal_rank_fusion(
        visual,
        semantic,
    )

    assert results[0].asset_id == "b"


def test_exact_rrf_score(rankings):
    visual, semantic = rankings

    results = weighted_reciprocal_rank_fusion(
        visual,
        semantic,
        rrf_k=60,
    )

    result = next(item for item in results if item.asset_id == "b")

    expected = 0.5 / 62 + 0.5 / 61

    assert result.fusion_score == pytest.approx(expected)


def test_visual_only_weight(rankings):
    visual, semantic = rankings

    results = weighted_reciprocal_rank_fusion(
        visual,
        semantic,
        visual_weight=1.0,
        semantic_weight=0.0,
    )

    assert [item.asset_id for item in results] == ["a", "b", "c"]


def test_semantic_only_weight(rankings):
    visual, semantic = rankings

    results = weighted_reciprocal_rank_fusion(
        visual,
        semantic,
        visual_weight=0.0,
        semantic_weight=1.0,
    )

    assert [item.asset_id for item in results] == ["b", "c", "d"]


def test_missing_visual_rank(rankings):
    visual, semantic = rankings

    results = weighted_reciprocal_rank_fusion(
        visual,
        semantic,
    )

    result = next(item for item in results if item.asset_id == "d")

    assert result.visual_rank is None
    assert result.visual_score is None
    assert result.visual_contribution == 0.0


def test_missing_semantic_rank(rankings):
    visual, semantic = rankings

    results = weighted_reciprocal_rank_fusion(
        visual,
        semantic,
    )

    result = next(item for item in results if item.asset_id == "a")

    assert result.semantic_rank is None
    assert result.semantic_score is None
    assert result.semantic_contribution == 0.0


def test_raw_scores_preserved(rankings):
    visual, semantic = rankings

    results = weighted_reciprocal_rank_fusion(
        visual,
        semantic,
    )

    result = next(item for item in results if item.asset_id == "b")

    assert result.visual_score == 0.90
    assert result.semantic_score == 0.35


def test_contribution_sum(rankings):
    visual, semantic = rankings

    results = weighted_reciprocal_rank_fusion(
        visual,
        semantic,
    )

    for result in results:
        assert result.fusion_score == pytest.approx(
            result.visual_contribution + result.semantic_contribution
        )


def test_empty_rankings():
    results = weighted_reciprocal_rank_fusion(
        [],
        [],
    )

    assert results == []


def test_duplicate_candidates():
    visual = [
        make_result("a"),
        make_result("a"),
        make_result("b"),
    ]

    results = weighted_reciprocal_rank_fusion(
        visual,
        [],
        visual_weight=1.0,
        semantic_weight=0.0,
    )

    assert len(results) == 2

    assert results[0].visual_rank == 1


def test_invalid_rrf_k():
    with pytest.raises(ValueError):
        weighted_reciprocal_rank_fusion(
            [],
            [],
            rrf_k=0,
        )


def test_deterministic_tie_breaking():
    results = weighted_reciprocal_rank_fusion(
        [make_result("b")],
        [make_result("a")],
    )

    assert [item.asset_id for item in results] == ["a", "b"]
