"""Tests for evaluation metrics."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from visual_asset_intelligence.evaluation.aesthetic_metrics import (  # noqa: E402
    calculate_regression_metrics,
)
from visual_asset_intelligence.evaluation.context_metrics import (  # noqa: E402
    calculate_scene_metrics,
)
from visual_asset_intelligence.evaluation.diversity_metrics import (  # noqa: E402
    calculate_intra_list_diversity,
    calculate_jaccard_similarity,
    calculate_top_k_overlap,
)
from visual_asset_intelligence.evaluation.ground_truth import (  # noqa: E402
    GroundTruthDataset,
    GroundTruthRecord,
)
from visual_asset_intelligence.evaluation.recommendation_metrics import (  # noqa: E402
    calculate_recommendation_quality,
)
from visual_asset_intelligence.evaluation.retrieval_metrics import (  # noqa: E402
    calculate_retrieval_metrics,
)


def test_perfect_regression():
    result = calculate_regression_metrics(
        [0.1, 0.5, 0.9],
        [0.1, 0.5, 0.9],
    )

    assert result.srcc == pytest.approx(1.0)
    assert result.plcc == pytest.approx(1.0)
    assert result.mae == 0.0
    assert result.rmse == 0.0


def test_constant_regression():
    result = calculate_regression_metrics(
        [0.1, 0.5, 0.9],
        [0.5, 0.5, 0.5],
    )

    assert result.srcc is None
    assert result.plcc is None


def test_regression_shape_mismatch():
    with pytest.raises(ValueError):
        calculate_regression_metrics([1, 2], [1])


def test_non_finite_regression():
    with pytest.raises(ValueError):
        calculate_regression_metrics([1], [float("nan")])


def test_scene_accuracy():
    result = calculate_scene_metrics(
        ["human", "animal", "plant"],
        ["human", "animal", "human"],
    )

    assert result.sample_count == 3
    assert result.accuracy == pytest.approx(2 / 3)


def test_invalid_scene():
    with pytest.raises(ValueError):
        calculate_scene_metrics(
            ["unknown"],
            ["human"],
        )


def test_perfect_retrieval():
    result = calculate_retrieval_metrics(
        ["a", "b", "c"],
        {"a": 3, "b": 2, "c": 1},
        k=3,
    )

    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.ndcg == pytest.approx(1.0)
    assert result.mrr == 1.0


def test_partial_retrieval():
    result = calculate_retrieval_metrics(
        ["x", "a", "y"],
        {"a": 1, "b": 1},
        k=3,
    )

    assert result.precision == pytest.approx(1 / 3)
    assert result.recall == 0.5
    assert result.mrr == 0.5


def test_no_relevant_assets():
    result = calculate_retrieval_metrics(
        ["a", "b"],
        {},
        k=2,
    )

    assert result.precision == 0.0
    assert result.recall is None
    assert result.ndcg is None


def test_duplicate_retrieval():
    with pytest.raises(ValueError):
        calculate_retrieval_metrics(
            ["a", "a"],
            {"a": 1},
        )


def test_invalid_relevance():
    with pytest.raises(ValueError):
        calculate_retrieval_metrics(
            ["a"],
            {"a": -1},
        )


def test_identical_embeddings():
    vectors = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
        ]
    )

    assert calculate_intra_list_diversity(vectors) == pytest.approx(0.0)


def test_orthogonal_embeddings():
    vectors = np.eye(3)

    assert calculate_intra_list_diversity(vectors) == pytest.approx(1.0)


def test_single_embedding():
    assert calculate_intra_list_diversity(np.array([[1.0, 0.0]])) is None


def test_zero_norm_embedding():
    with pytest.raises(ValueError):
        calculate_intra_list_diversity(
            np.array(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                ]
            )
        )


def test_top_k_overlap():
    assert calculate_top_k_overlap(
        ["a", "b", "c"],
        ["b", "c", "d"],
        k=3,
    ) == pytest.approx(2 / 3)


def test_jaccard_similarity():
    assert calculate_jaccard_similarity(
        ["a", "b", "c"],
        ["b", "c", "d"],
        k=3,
    ) == pytest.approx(0.5)


@pytest.fixture
def reference_dataset():
    records = {}

    for asset_id, score, scene in [
        ("a", 0.8, "landscape"),
        ("b", 0.6, "human"),
        ("c", 0.4, None),
    ]:
        records[asset_id] = GroundTruthRecord(
            asset_id=asset_id,
            filename=f"{asset_id}.jpg",
            overall_score=score,
            attributes={"Content": score},
            scene_label=scene,
            scene_label_source=("cadb_match" if scene else "missing"),
        )

    return GroundTruthDataset(
        manifest_sha256="synthetic",
        records=records,
    )


def test_reference_recommendation_quality(
    reference_dataset,
):
    result = calculate_recommendation_quality(
        ["a", "b", "c"],
        reference_dataset,
        k=3,
        target_scene="landscape",
    )

    assert result.mean_aesthetic == pytest.approx(0.6)
    assert result.scene_match == 0.5
    assert result.scene_coverage == pytest.approx(2 / 3)
    assert result.scene_labeled_count == 2


def test_unknown_recommendation_asset(
    reference_dataset,
):
    with pytest.raises(ValueError):
        calculate_recommendation_quality(
            ["unknown"],
            reference_dataset,
        )


def test_empty_recommendation(reference_dataset):
    result = calculate_recommendation_quality(
        [],
        reference_dataset,
    )

    assert result.returned_count == 0
    assert result.mean_aesthetic is None
    assert result.scene_match is None
