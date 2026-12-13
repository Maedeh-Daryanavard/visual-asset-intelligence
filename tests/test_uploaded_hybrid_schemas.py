"""Tests for uploaded-image hybrid request validation."""

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.schemas.uploaded_hybrid_search import (
    UploadedHybridSearchRequest,
)


def test_visual_only_request():
    request = UploadedHybridSearchRequest()

    assert request.query is None
    assert request.visual_weight == 0.5


def test_hybrid_request():
    request = UploadedHybridSearchRequest(
        query="Mountain landscape",
    )

    assert request.query == "Mountain landscape"


def test_query_whitespace():
    request = UploadedHybridSearchRequest(
        query="  Mountains  ",
    )

    assert request.query == "Mountains"


def test_metadata_filters():
    request = UploadedHybridSearchRequest(
        filters={
            "orientation": "square",
            "min_width": 200,
        }
    )

    assert request.filters is not None
    assert request.filters.orientation == "square"


def test_semantic_only_weight():
    request = UploadedHybridSearchRequest(
        query="Mountains",
        visual_weight=0.0,
        semantic_weight=1.0,
    )

    assert request.visual_weight == 0.0


@pytest.mark.parametrize(
    "values",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "a" * 1001},
        {"top_k": 0},
        {"top_k": 101},
        {"candidate_k": 0},
        {"candidate_k": 101},
        {"top_k": 10, "candidate_k": 5},
        {"visual_weight": -0.1},
        {"semantic_weight": 1.1},
        {"rrf_k": 0},
        {"rrf_k": 1001},
        {"visual_weight": 0.0},
        {
            "query": "Mountains",
            "visual_weight": 0.0,
            "semantic_weight": 0.0,
        },
    ],
)
def test_invalid_requests(values):

    with pytest.raises(ValidationError):
        UploadedHybridSearchRequest(
            **values,
        )
