"""Model-free coverage for the catalog language and argument boundary."""

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.agent.catalog_questions import plan_catalog_question
from visual_asset_intelligence.schemas.catalog_query import (
    CatalogQuery,
    CoverageRow,
    SummaryRow,
)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How many images are in the catalog?", {"operation": "asset_count"}),
        ("COUNT PHOTOS", {"operation": "asset_count"}),
        (
            "How many landscape images?",
            {"operation": "scene_count", "scene": "landscape"},
        ),
        ("Count images by scene", {"operation": "scene_distribution"}),
        ("Show the scene distribution", {"operation": "scene_distribution"}),
        (
            "What is the average aesthetic score for landscape images?",
            {"operation": "aesthetic_summary", "scene": "landscape"},
        ),
        ("Aesthetic summary", {"operation": "aesthetic_summary"}),
        (
            "Show the top 5 landscape images by aesthetic score",
            {"operation": "top_aesthetic", "scene": "landscape", "limit": 5},
        ),
        (
            "Top 1 photos by aesthetic score",
            {"operation": "top_aesthetic", "limit": 1},
        ),
        (
            "How many images have visual metadata?",
            {"operation": "visual_metadata_coverage"},
        ),
    ],
)
def test_supported_questions(question, expected):
    assert plan_catalog_question(question) == CatalogQuery(**expected)


@pytest.mark.parametrize(
    "question",
    [
        "SELECT * FROM assets",
        "Count images; DROP TABLE assets",
        "Count images and delete them",
        "Count images and count photos by scene",
        "Don't count images",
        "How many unknown images?",
        "Top 0 images by aesthetic score",
        "Top 11 images by aesthetic score",
        "Top 999999 images by aesthetic score",
        "Show me passwords",
        "Count images where filename is 'x'",
        "Count images LIMIT 100",
        "",
        "x" * 513,
    ],
)
def test_unsupported_questions_never_produce_a_query(question):
    assert plan_catalog_question(question) is None


@pytest.mark.parametrize(
    "payload",
    [
        {"operation": "delete"},
        {"operation": "asset_count", "sql": "SELECT * FROM assets"},
        {"operation": "asset_count", "table": "user_profiles"},
        {"operation": "asset_count", "scene": "landscape"},
        {"operation": "scene_count"},
        {"operation": "scene_count", "scene": "landscape' OR 1=1"},
        {"operation": "scene_distribution", "limit": 10},
        {"operation": "top_aesthetic", "limit": True},
        {"operation": "top_aesthetic", "limit": "5"},
        {"operation": "top_aesthetic", "limit": 11},
    ],
)
def test_invalid_arguments_rejected(payload):
    with pytest.raises(ValidationError):
        CatalogQuery.model_validate(payload, strict=True)


def test_empty_summary_and_nonfinite_evidence():
    SummaryRow(asset_count=0, mean_score=None, min_score=None, max_score=None)
    with pytest.raises(ValidationError):
        SummaryRow(asset_count=1, mean_score=float("nan"), min_score=0.1, max_score=0.9)
    with pytest.raises(ValidationError):
        SummaryRow(asset_count=0, mean_score=0.0, min_score=None, max_score=None)


def test_coverage_union_not_sum():
    row = CoverageRow(
        catalog_assets=5,
        with_approved_metadata=2,
        with_unreviewed_metadata=2,
        with_nonrejected_metadata=3,
    )
    assert row.with_nonrejected_metadata == 3
    with pytest.raises(ValidationError):
        CoverageRow(
            catalog_assets=5,
            with_approved_metadata=2,
            with_unreviewed_metadata=2,
            with_nonrejected_metadata=1,
        )
