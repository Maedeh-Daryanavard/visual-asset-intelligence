"""Offline tests of the exact assistant and document HTTP contracts."""

from copy import deepcopy
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

pytest.importorskip("requests")

from frontend.api_client import ApiClient, ApiError  # noqa: E402
from frontend.assistant_client import (  # noqa: E402
    AssistantClient,
    build_agent_request,
    safe_validation_message,
)
from visual_asset_intelligence.schemas.agent_orchestration import (  # noqa: E402
    AgentPlan,
)
from visual_asset_intelligence.schemas.document_rag import RagQuery  # noqa: E402

TOKEN = "a" * 64
ASSET = "b" * 64


def ready_plan():
    return {
        "status": "ready_for_confirmation",
        "source": "explicit_rule",
        "reason": "Explicit image search.",
        "rule_intent": "image_search",
        "tool_call": {
            "name": "image_search",
            "arguments": {"query": "mountains", "top_k": 5},
        },
    }


def preview_record():
    return {
        "plan": ready_plan(),
        "confirmation_token": TOKEN,
        "expires_in_seconds": 120,
    }


def run_record():
    return {
        "plan": ready_plan(),
        "result": {
            "name": "image_search",
            "data": {"status": "ok", "count": 0, "results": []},
        },
    }


def source_record():
    return {
        "evidence_id": 1,
        "chunk_id": "c" * 64,
        "source": "docs/assistant_api.md",
        "source_sha256": "d" * 64,
        "char_start": 0,
        "char_end": 24,
        "line_start": 1,
        "line_end": 1,
        "retrieval_rank": 1,
        "retrieval_score": 0.03,
        "text": "Plans expire in 120 sec.",
    }


def rag_record(*, answer=False):
    row = source_record()
    result = {
        "question": "When?",
        "mode": "search",
        "status": "search_results",
        "related_sources": [row],
        "related_sources_notice": "Search results, not verified answers.",
        "corpus_sha256": "e" * 64,
        "index_sha256": "f" * 64,
        "elapsed_ms": 12.0,
    }
    if answer:
        result.update(
            mode="experimental_qa",
            status="answered",
            answer="120 sec.",
            answer_span={
                "text": "120 sec.",
                "source": row["source"],
                "source_sha256": row["source_sha256"],
                "chunk_id": row["chunk_id"],
                "char_start": 16,
                "char_end": 24,
                "line_start": 1,
                "line_end": 1,
            },
            citations=[deepcopy(row)],
            answer_notice="Experimental extractive answer.",
            reader={
                "model": "reader",
                "revision": "revision",
                "threshold": 3.0,
                "best_margin": 4.0,
            },
        )
    return result


@pytest.fixture
def transport():
    client = Mock(spec=ApiClient)
    client.base_url = "http://127.0.0.1:8000"
    return client


def test_configuration_handles_json_list(transport):
    transport.get.return_value = {
        "enabled": True,
        "routing_mode": "rules",
        "available_tools": ["image_search", "catalog_query"],
    }
    assert AssistantClient(transport).configuration().available_tools == (
        "image_search",
        "catalog_query",
    )
    transport.get.assert_called_once_with("/assistant/config")
    transport.get.return_value = {"enabled": False}
    assert not AssistantClient(transport).rag_configuration().enabled


def test_request_only_contains_explicit_context(transport):
    transport.post.return_value = preview_record()
    request = build_agent_request("  Find mountains  ")
    response = AssistantClient(transport).plan(request)
    assert response.confirmation_token == TOKEN
    transport.post.assert_called_once_with(
        "/assistant/plan", {"message": "Find mountains"}
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"message": " "},
        {"message": "x" * 513},
        {"message": "x", "asset_id": "../a.jpg"},
        {"message": "x", "top_k": 11},
        {"message": "x", "target_scene": "unknown"},
    ],
)
def test_invalid_context(kwargs):
    with pytest.raises(ValidationError) as err:
        build_agent_request(**kwargs)
    assert "input_value" not in safe_validation_message(err.value)


@pytest.mark.parametrize(
    "kind",
    ["bad_token", "missing_token", "unsafe_argument", "invalid_ttl", "unknown_tool"],
)
def test_malformed_preview_is_rejected(transport, kind):
    record = preview_record()
    if kind == "bad_token":
        record["confirmation_token"] = "private-token"
    elif kind == "missing_token":
        record["confirmation_token"] = None
    elif kind == "unsafe_argument":
        record["plan"]["tool_call"]["arguments"]["path"] = "secret"
    elif kind == "invalid_ttl":
        record["expires_in_seconds"] = 601
    else:
        record["plan"]["tool_call"]["name"] = "delete_files"
    transport.post.return_value = record
    with pytest.raises(ApiError, match="invalid assistant response") as err:
        AssistantClient(transport).plan(build_agent_request("Find mountains"))
    assert "private-token" not in str(err.value)
    assert transport.post.call_count == 1


def test_confirm_exact_opaque_token(transport):
    transport.post.return_value = run_record()
    plan = AgentPlan.model_validate(ready_plan())
    response = AssistantClient(transport).execute(TOKEN, plan)
    assert response.result.name == "image_search"
    transport.post.assert_called_once_with(
        "/assistant/execute", {"confirmation_token": TOKEN, "confirm": True}
    )


@pytest.mark.parametrize("kind", ["different_plan", "different_tool", "no_result"])
def test_execution_mismatch_rejected(transport, kind):
    record = run_record()
    if kind == "different_plan":
        record["plan"]["tool_call"]["arguments"]["top_k"] = 10
    elif kind == "different_tool":
        record["result"]["name"] = "catalog_query"
    else:
        record["result"] = None
    transport.post.return_value = record
    with pytest.raises(ApiError, match="invalid assistant response"):
        AssistantClient(transport).execute(
            TOKEN, AgentPlan.model_validate(ready_plan())
        )
    assert transport.post.call_count == 1


def test_cancel_only_token(transport):
    transport.post.return_value = {"status": "cancelled"}
    assert AssistantClient(transport).cancel(TOKEN).status == "cancelled"
    transport.post.assert_called_once_with(
        "/assistant/cancel", {"confirmation_token": TOKEN}
    )


@pytest.mark.parametrize("answer", [False, True])
def test_document_contract(transport, answer):
    result = rag_record(answer=answer)
    transport.post.return_value = result
    query = RagQuery(question="When?", mode=result["mode"])
    decoded = AssistantClient(transport).documents(query)
    assert decoded.status == result["status"]
    assert bool(decoded.citations) == answer
    transport.post.assert_called_once_with("/rag/query", query.model_dump())


@pytest.mark.parametrize(
    "kind",
    ["wrong_question", "wrong_mode", "bad_citation", "search_promoted_to_answer"],
)
def test_document_mismatch_rejected(transport, kind):
    result = rag_record(answer=kind != "search_promoted_to_answer")
    mode = result["mode"]
    if kind == "wrong_question":
        result["question"] = "Other?"
    elif kind == "wrong_mode":
        result = rag_record()
    elif kind == "bad_citation":
        result["answer"] = "900 days"
    else:
        result["answer"] = "Unsupported answer"
    transport.post.return_value = result
    with pytest.raises(ApiError, match="invalid assistant response"):
        AssistantClient(transport).documents(RagQuery(question="When?", mode=mode))


def test_http_transport_disables_redirects():
    response = Mock(status_code=200)
    response.json.return_value = preview_record()
    with patch("frontend.api_client.requests.request", return_value=response) as call:
        AssistantClient(ApiClient("http://localhost:8000")).plan(
            build_agent_request("Find mountains", asset_id=ASSET)
        )
    assert call.call_args.args == ("POST", "http://localhost:8000/assistant/plan")
    assert call.call_args.kwargs["allow_redirects"] is False
    assert call.call_args.kwargs["timeout"] == 180
