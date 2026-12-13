"""Validation tests for hybrid search schemas."""

import pytest
from pydantic import ValidationError

from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
)


def test_visual_only_request():
    request = HybridSearchRequest(
        asset_id="a" * 64,
    )

    assert request.query is None


def test_semantic_only_request():
    request = HybridSearchRequest(
        query="Mountain landscape",
    )

    assert request.asset_id is None


def test_hybrid_request():
    request = HybridSearchRequest(
        asset_id="a" * 64,
        query="Mountain landscape",
    )

    assert request.top_k == 5
    assert request.candidate_k == 20


def test_missing_inputs():
    with pytest.raises(ValidationError):
        HybridSearchRequest()


def test_invalid_asset_id():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            asset_id="invalid",
        )


def test_blank_query():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            query="   ",
        )


def test_query_whitespace():
    request = HybridSearchRequest(
        query="  Mountain landscape  ",
    )

    assert request.query == "Mountain landscape"


def test_candidate_k_smaller_than_top_k():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            query="Landscape",
            top_k=10,
            candidate_k=5,
        )


def test_invalid_weight():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            query="Landscape",
            semantic_weight=1.5,
        )


def test_zero_active_weights():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            asset_id="a" * 64,
            query="Landscape",
            visual_weight=0.0,
            semantic_weight=0.0,
        )


def test_visual_only_zero_weight():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            asset_id="a" * 64,
            visual_weight=0.0,
        )


def test_semantic_only_zero_weight():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            query="Landscape",
            semantic_weight=0.0,
        )


def test_invalid_rrf_constant():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            query="Landscape",
            rrf_k=0,
        )


def test_invalid_top_k():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            query="Landscape",
            top_k=101,
        )
