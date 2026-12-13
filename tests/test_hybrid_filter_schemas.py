"""Regression tests for hybrid metadata filtering schemas."""

from visual_asset_intelligence.schemas.hybrid_search import (
    HybridSearchRequest,
    HybridSearchResponse,
)


def test_metadata_filter_request_field():
    request = HybridSearchRequest(
        query="Mountain landscape",
        filters={
            "orientation": "square",
            "min_width": 200,
        },
    )

    assert request.filters is not None
    assert request.filters.orientation == "square"
    assert request.filters.min_width == 200


def test_metadata_filter_response_fields():
    required_fields = {
        "filters",
        "eligible_assets",
        "filter_latency_ms",
    }

    assert required_fields.issubset(HybridSearchResponse.model_fields)


def test_metadata_filter_response_serialization():
    response = HybridSearchResponse(
        query_asset_id=None,
        query="Mountain landscape",
        visual_weight=0.0,
        semantic_weight=1.0,
        rrf_k=60,
        filters={"min_width": 100000},
        eligible_assets=0,
        visual_candidates=0,
        semantic_candidates=0,
        unique_candidates=0,
        count=0,
        results=[],
        filter_latency_ms=2.5,
        visual_latency_ms=0.0,
        semantic_latency_ms=0.0,
        fusion_latency_ms=0.0,
        total_latency_ms=2.5,
    )

    data = response.model_dump(mode="json")

    assert data["eligible_assets"] == 0
    assert data["filter_latency_ms"] == 2.5
    assert data["filters"]["min_width"] == 100000
