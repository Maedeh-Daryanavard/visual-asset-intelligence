"""Tests for deterministic recommendation explanations."""

import json
from dataclasses import asdict

import pytest

from visual_asset_intelligence.recommendation.explanations import (
    build_criterion_explanation,
    explain_exclusion,
    explain_ranking,
)
from visual_asset_intelligence.recommendation.policy_ranking import (
    score_candidate_with_policy,
)
from visual_asset_intelligence.recommendation.reranking import (
    RankingCandidate,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationWeights,
)


def make_outcome(
    *,
    weights=None,
    target_scene="landscape",
    policy="redistribute",
    **overrides,
):
    values = {
        "asset_id": "a" * 64,
        "filename": "image.jpg",
        "retrieval_rank": 4,
        "fusion_score": 0.9 / 61,
        "overall_score": 0.8,
        "scene_label": "landscape",
        "scene_confidence": 0.85,
    }

    values.update(overrides)

    return score_candidate_with_policy(
        RankingCandidate(**values),
        weights=weights or RecommendationWeights(),
        target_scene=target_scene,
        policy=policy,
    )


def explain(outcome=None, **overrides):
    arguments = {
        "recommendation_rank": 1,
        "target_scene": "landscape",
    }

    arguments.update(overrides)

    return explain_ranking(
        outcome or make_outcome(),
        **arguments,
    )


def test_basic_explanation():
    result = explain()

    assert result.filename == "image.jpg"
    assert result.final_score == pytest.approx(0.89)
    assert len(result.criteria) == 3


def test_rank_improvement():
    result = explain()

    assert result.retrieval_rank == 4
    assert result.recommendation_rank == 1
    assert result.rank_change == 3
    assert "Rank improved from 4 to 1." in result.summary


def test_rank_decrease():
    result = explain(recommendation_rank=6)

    assert result.rank_change == -2
    assert "Rank decreased from 4 to 6." in result.summary


def test_rank_unchanged():
    result = explain(recommendation_rank=4)

    assert result.rank_change == 0
    assert "Retrieval rank was unchanged." in result.summary


def test_contribution_values():
    result = explain()

    assert [item.contribution for item in result.criteria] == pytest.approx(
        [0.54, 0.20, 0.15]
    )


def test_contribution_sum():
    result = explain()

    assert sum(item.contribution for item in result.criteria) == pytest.approx(
        result.final_score
    )


def test_contribution_shares_sum_to_one():
    result = explain()

    assert sum(item.contribution_share for item in result.criteria) == pytest.approx(
        1.0
    )


def test_retrieval_share():
    result = explain()

    assert result.criteria[0].contribution_share == (pytest.approx(0.54 / 0.89))


def test_dominant_retrieval():
    assert explain().dominant_criterion == "retrieval"


def test_dominant_aesthetic():
    outcome = make_outcome(
        weights=RecommendationWeights(
            retrieval=0.1,
            aesthetic=0.8,
            context=0.1,
        )
    )

    assert explain(outcome).dominant_criterion == "aesthetic"


def test_dominant_context():
    outcome = make_outcome(
        weights=RecommendationWeights(
            retrieval=0.1,
            aesthetic=0.1,
            context=0.8,
        )
    )

    assert explain(outcome).dominant_criterion == "context"


def test_scene_match():
    result = explain()

    assert result.predicted_scene == "landscape"
    assert result.target_scene == "landscape"
    assert "Predicted scene matches" in result.summary


def test_scene_mismatch():
    result = explain(make_outcome(scene_label="animal"))

    assert "does not match" in result.summary
    assert result.criteria[2].score == 0.0
    assert result.criteria[2].available


def test_missing_aesthetic():
    result = explain(make_outcome(overall_score=None))

    assert result.missing_components == ("aesthetic",)
    assert result.weights_redistributed
    assert result.criteria[1].score is None
    assert not result.criteria[1].available
    assert not result.criteria[1].active
    assert result.criteria[1].contribution == 0.0


def test_missing_context():
    result = explain(make_outcome(scene_label=None))

    assert result.missing_components == ("context",)
    assert result.weights_redistributed
    assert not result.criteria[2].available


def test_all_predictions_missing():
    result = explain(
        make_outcome(
            overall_score=None,
            scene_label=None,
            scene_confidence=None,
        )
    )

    assert result.missing_components == (
        "aesthetic",
        "context",
    )

    assert result.criteria[0].effective_weight == 1.0
    assert result.final_score == pytest.approx(0.9)


def test_no_target_scene():
    result = explain(
        make_outcome(target_scene=None),
        target_scene=None,
    )

    assert result.target_scene is None
    assert not result.criteria[2].active
    assert result.missing_components == ()


def test_zero_weight_is_inactive():
    result = explain(
        make_outcome(
            weights=RecommendationWeights(
                retrieval=1,
                aesthetic=0,
                context=0,
            )
        )
    )

    assert result.criteria[1].available
    assert not result.criteria[1].active
    assert not result.criteria[2].active


def test_zero_score_is_available():
    result = explain(make_outcome(overall_score=0.0))

    assert result.criteria[1].available
    assert result.criteria[1].active
    assert result.criteria[1].score == 0.0


def test_zero_final_score():
    result = explain(
        make_outcome(
            fusion_score=0.0,
            overall_score=0.0,
            scene_label="animal",
        )
    )

    assert result.final_score == 0.0
    assert result.dominant_criterion is None

    assert all(item.contribution_share == 0.0 for item in result.criteria)


def test_complete_prediction_message():
    result = explain()

    assert not result.weights_redistributed
    assert result.missing_components == ()
    assert "All required ranking criteria" in result.summary


def test_exclusion_explanation():
    outcome = make_outcome(
        overall_score=None,
        policy="exclude",
    )

    result = explain_exclusion(outcome)

    assert result.filename == "image.jpg"
    assert result.missing_components == ("aesthetic",)
    assert result.reason == "missing_required_prediction"
    assert "was excluded" in result.summary


def test_explain_exclusion_rejects_included_candidate():
    with pytest.raises(ValueError):
        explain_exclusion(make_outcome())


def test_explain_ranking_rejects_excluded_candidate():
    with pytest.raises(ValueError):
        explain(
            make_outcome(
                overall_score=None,
                policy="exclude",
            )
        )


@pytest.mark.parametrize(
    "rank",
    [0, -1, True, 1.5],
)
def test_invalid_recommendation_rank(rank):
    with pytest.raises(ValueError):
        explain(recommendation_rank=rank)


def test_json_serialization():
    result = explain()

    payload = json.dumps(
        asdict(result),
        allow_nan=False,
    )

    decoded = json.loads(payload)

    assert decoded["filename"] == "image.jpg"
    assert len(decoded["criteria"]) == 3


def test_deterministic_explanation():
    outcome = make_outcome()

    assert explain(outcome) == explain(outcome)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("score", -0.1),
        ("score", 1.1),
        ("score", float("nan")),
        ("score", None),
        ("weight", -0.1),
        ("weight", 1.1),
        ("weight", float("inf")),
        ("contribution", -0.1),
        ("contribution", float("nan")),
        ("contribution", 0.3),
        ("final_score", -0.1),
        ("final_score", float("inf")),
        ("final_score", 0.1),
    ],
)
def test_invalid_criterion(field, value):
    arguments = {
        "name": "retrieval",
        "score": 0.8,
        "weight": 0.5,
        "contribution": 0.4,
        "final_score": 0.8,
    }

    arguments[field] = value

    with pytest.raises(ValueError):
        build_criterion_explanation(**arguments)
