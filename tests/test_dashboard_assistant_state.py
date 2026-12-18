"""Model-free lifecycle tests for the dashboard's bounded local conversation."""

from unittest.mock import Mock, patch

import pytest

pytest.importorskip("requests")

from frontend.api_client import ApiError  # noqa: E402
from frontend.assistant_client import (  # noqa: E402
    AssistantClient,
    build_agent_request,
)
from frontend.assistant_state import (  # noqa: E402
    MAX_TURNS,
    AssistantSession,
    session_for_backend,
)
from visual_asset_intelligence.schemas.agent_orchestration import AgentRun  # noqa: E402
from visual_asset_intelligence.schemas.assistant import (  # noqa: E402
    AssistantCancelled,
    AssistantPreview,
)
from visual_asset_intelligence.schemas.document_rag import (  # noqa: E402
    RagQuery,
    RagResponse,
)

BACKEND = "http://127.0.0.1:8000"
TOKEN = "a" * 64


@pytest.fixture
def client():
    client = Mock(spec=AssistantClient)
    client.backend = BACKEND
    preview = AssistantPreview.model_validate(
        {
            "plan": {
                "status": "ready_for_confirmation",
                "source": "explicit_rule",
                "reason": "Find images.",
                "tool_call": {
                    "name": "image_search",
                    "arguments": {"query": "mountains", "top_k": 5},
                },
            },
            "confirmation_token": TOKEN,
            "expires_in_seconds": 120,
        }
    )
    client.plan.return_value = preview
    client.execute.return_value = AgentRun(
        plan=preview.plan,
        result={"name": "image_search", "data": {"count": 0, "results": []}},
    )
    client.cancel.return_value = AssistantCancelled()
    client.documents.return_value = RagResponse(
        question="When?",
        mode="search",
        status="search_results",
        related_sources=[],
        related_sources_notice="Search results, not answers.",
        corpus_sha256="b" * 64,
        index_sha256="c" * 64,
        elapsed_ms=10.0,
    )
    return client


def preview(client):
    session = AssistantSession(BACKEND)
    session.preview(client, build_agent_request("Find mountains"))
    return session


def test_preview_never_executes(client):
    session = preview(client)
    assert session.has_pending
    assert session.history[-1].status == "awaiting_confirmation"
    assert TOKEN not in repr(session.history)
    assert TOKEN not in repr(session)
    client.execute.assert_not_called()
    client.documents.assert_not_called()


def test_explicit_confirm_only_once(client):
    session = preview(client)
    session.confirm(client)
    assert session.history[-1].status == "completed"
    assert not session.has_pending
    client.execute.assert_called_once_with(TOKEN, client.plan.return_value.plan)
    with pytest.raises(ValueError, match="No current plan"):
        session.confirm(client)
    assert client.execute.call_count == 1


def test_cancel_no_execution(client):
    session = preview(client)
    session.cancel(client)
    assert session.history[-1].status == "cancelled"
    client.cancel.assert_called_once_with(TOKEN)
    client.execute.assert_not_called()
    assert not session.has_pending


def test_pending_blocks_replacement_documents_and_reset(client):
    session = preview(client)
    with pytest.raises(ValueError, match="Confirm or cancel"):
        session.preview(client, build_agent_request("Other"))
    with pytest.raises(ValueError, match="Confirm or cancel"):
        session.query_documents(client, RagQuery(question="When?"))
    with pytest.raises(ValueError, match="Confirm or cancel"):
        session.clear()
    client.plan.assert_called_once()
    client.documents.assert_not_called()


def test_expired_plan_is_not_executed(client):
    with patch("frontend.assistant_state.monotonic", return_value=100.0):
        session = preview(client)
    with patch("frontend.assistant_state.monotonic", return_value=220.0):
        assert session.remaining_seconds() == 0
        with pytest.raises(ValueError, match="No current plan"):
            session.confirm(client)
    assert session.history[-1].status == "expired"
    client.execute.assert_not_called()


def test_slow_plan_response_does_not_extend_approval(client):
    def delayed(_):
        clock.return_value = 221.0
        return record

    record = client.plan.return_value
    client.plan.side_effect = delayed
    with patch("frontend.assistant_state.monotonic", return_value=100.0) as clock:
        session = preview(client)
    assert not session.has_pending
    assert session.history[-1].status == "expired"


@pytest.mark.parametrize("status", [None, 409, 429, 503])
def test_failed_confirmation_has_no_retry(client, status):
    session = preview(client)
    client.execute.side_effect = ApiError("Request not verified.", status=status)
    session.confirm(client)
    assert session.history[-1].status == "outcome_unconfirmed"
    assert not session.has_pending
    assert session.history[-1].result is None
    with pytest.raises(ValueError, match="No current plan"):
        session.confirm(client)
    assert client.execute.call_count == 1


def test_failed_cancellation_discards_token(client):
    session = preview(client)
    client.cancel.side_effect = ApiError("Timeout")
    session.cancel(client)
    assert session.history[-1].status == "outcome_unconfirmed"
    assert not session.has_pending
    client.execute.assert_not_called()


def test_backend_change_never_reuses_approval(client):
    session = preview(client)
    client.backend = "http://localhost:8001"
    with pytest.raises(ValueError, match="changed backend"):
        session.confirm(client)
    new = session_for_backend(session, client.backend)
    assert new is not session and not new.has_pending and not new.history
    assert session_for_backend(new, client.backend) is new
    client.execute.assert_not_called()
    client.cancel.assert_not_called()


@pytest.mark.parametrize("status", ["clarify", "unsupported", "unavailable"])
def test_nonready_no_confirmation(client, status):
    client.plan.return_value = AssistantPreview.model_validate(
        {"plan": {"status": status, "source": "policy", "reason": "No action."}}
    )
    session = preview(client)
    assert session.history[-1].status == status and not session.has_pending
    client.execute.assert_not_called()


def test_document_history_is_display_only_and_bounded(client):
    session = AssistantSession(BACKEND)
    query = RagQuery(question="When?")
    for _ in range(MAX_TURNS + 3):
        session.query_documents(client, query)
    assert len(session.history) == MAX_TURNS
    assert session.history[-1].documents.status == "search_results"
    assert session.history[-1].documents.answer is None
    assert session.history[-1].plan is None
    assert all(call.args == (query,) for call in client.documents.call_args_list)
    client.execute.assert_not_called()
    client.plan.assert_not_called()
    session.clear()
    assert not session.history


def test_planning_and_documents_errors_do_not_create_pending(client):
    client.plan.side_effect = ApiError("No API")
    session = preview(client)
    assert session.history[-1].status == "error" and not session.has_pending
    client.documents.side_effect = ApiError("Not configured")
    session.query_documents(client, RagQuery(question="When?"))
    assert session.history[-1].status == "error"
    client.execute.assert_not_called()


def test_modified_visible_plan_is_never_executed(client):
    session = preview(client)
    # Frozen Pydantic plans still have mutable nested dictionaries.
    session.history[-1].plan.tool_call.arguments["top_k"] = 9
    session.confirm(client)
    client.execute.assert_not_called()
    assert session.history[-1].status == "error"
    assert not session.has_pending
