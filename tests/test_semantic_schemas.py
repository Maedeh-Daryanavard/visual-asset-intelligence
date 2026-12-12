"""Tests for semantic search request validation."""

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.schemas.semantic_search import (
    TextSearchRequest,
)


def test_valid_query():
    request = TextSearchRequest(query="A mountain landscape")

    assert request.query == "A mountain landscape"
    assert request.top_k == 5
    assert request.score_threshold is None


def test_query_whitespace_removed():
    request = TextSearchRequest(query="  A landscape  ")

    assert request.query == "A landscape"


@pytest.mark.parametrize(
    "query",
    ["", " ", "   ", "\n\t"],
)
def test_empty_query(query):
    with pytest.raises(ValidationError):
        TextSearchRequest(query=query)


def test_query_too_long():
    with pytest.raises(ValidationError):
        TextSearchRequest(query="a" * 1001)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 101],
)
def test_invalid_top_k(top_k):
    with pytest.raises(ValidationError):
        TextSearchRequest(
            query="A landscape",
            top_k=top_k,
        )


@pytest.mark.parametrize(
    "threshold",
    [-1.1, 1.1],
)
def test_invalid_threshold(threshold):
    with pytest.raises(ValidationError):
        TextSearchRequest(
            query="A landscape",
            score_threshold=threshold,
        )


def test_valid_threshold():
    request = TextSearchRequest(
        query="A landscape",
        score_threshold=0.25,
    )

    assert request.score_threshold == 0.25
