"""Offline Streamlit interactions with mocked HTTP responses."""

from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("requests")

from streamlit.testing.v1 import AppTest  # noqa: E402

from frontend.api_client import ApiClient, ApiError  # noqa: E402

PAGE = Path(__file__).resolve().parents[1] / "frontend" / "pages" / "6_AI_Assistant.py"
TOKEN = "a" * 64
ASSET = "b" * 64


def plan_record():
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


class MockBackend:
    def __init__(self):
        self.posts = []
        self.enabled = True
        self.experimental = True
        self.fail_execute = False
        self.qa_result = None
        self.image_rows = []

    def get(self, path, **_):
        if path == "/assistant/config":
            return {
                "enabled": self.enabled,
                "routing_mode": "rules",
                "available_tools": ["image_search", "catalog_query"],
            }
        if path == "/rag/config":
            return {
                "enabled": self.enabled,
                "experimental_qa_enabled": self.experimental,
                "status": "configured" if self.enabled else "disabled",
            }
        raise AssertionError(f"Unexpected GET: {path}")

    def post(self, path, payload, **_):
        self.posts.append((path, payload))
        if path == "/assistant/plan":
            return {
                "plan": plan_record(),
                "confirmation_token": TOKEN,
                "expires_in_seconds": 120,
            }
        if path == "/assistant/execute":
            if self.fail_execute:
                raise ApiError("Request timed out.")
            return {
                "plan": plan_record(),
                "result": {
                    "name": "image_search",
                    "data": {
                        "status": "ok",
                        "count": len(self.image_rows),
                        "results": self.image_rows,
                    },
                },
            }
        if path == "/assistant/cancel":
            return {"status": "cancelled"}
        if path == "/rag/query":
            if self.qa_result is not None:
                return self.qa_result
            return {
                "question": payload["question"],
                "mode": payload["mode"],
                "status": "search_results",
                "related_sources": [],
                "related_sources_notice": "Search results, not verified answers.",
                "corpus_sha256": "c" * 64,
                "index_sha256": "d" * 64,
                "elapsed_ms": 10.0,
            }
        raise AssertionError(f"Unexpected POST: {path}")


@pytest.fixture
def backend():
    fake = MockBackend()
    with (
        patch.object(ApiClient, "get", side_effect=fake.get),
        patch.object(ApiClient, "post", side_effect=fake.post),
    ):
        yield fake


def start():
    app = AppTest.from_file(str(PAGE))
    app.run(timeout=30)
    assert not app.exception
    return app


def submit(app, text):
    app.chat_input[0].set_value(text).run(timeout=30)
    assert not app.exception


def test_preview_confirmation_and_no_replay(backend):
    app = start()
    submit(app, "Find mountains")
    assert [path for path, _ in backend.posts] == ["/assistant/plan"]
    assert app.chat_input[0].disabled
    app.button(key="assistant_confirm").click().run(timeout=30)
    assert not app.exception
    assert backend.posts[-1] == (
        "/assistant/execute",
        {"confirmation_token": TOKEN, "confirm": True},
    )
    assert app.session_state["assistant_conversation"].history[-1].status == "completed"
    app.run(timeout=30)
    assert not app.exception and len(backend.posts) == 2


def test_cancel_and_context(backend):
    app = start()
    app.text_input(key="assistant_asset_id").set_value(ASSET).run(timeout=30)
    submit(app, "Find mountains")
    assert backend.posts[0][1]["asset_id"] == ASSET
    app.button(key="assistant_cancel").click().run(timeout=30)
    assert not app.exception
    assert backend.posts[-1] == ("/assistant/cancel", {"confirmation_token": TOKEN})
    assert len(backend.posts) == 2


def test_document_search_independent_from_tools(backend):
    app = start()
    app.radio(key="assistant_workspace").set_value("Documents").run(timeout=30)
    submit(app, "When?")
    assert backend.posts == [("/rag/query", {"question": "When?", "mode": "search"})]
    assert (
        app.session_state["assistant_conversation"].history[-1].documents.answer is None
    )
    assert not app.exception


def test_failed_execution_cannot_be_replayed(backend):
    backend.fail_execute = True
    app = start()
    submit(app, "Find mountains")
    app.button(key="assistant_confirm").click().run(timeout=30)
    assert not app.exception
    assert (
        app.session_state["assistant_conversation"].history[-1].status
        == "outcome_unconfirmed"
    )
    app.run(timeout=30)
    assert len(backend.posts) == 2
    assert not any(b.key == "assistant_confirm" for b in app.button)


def test_disabled_and_experimental_gate(backend):
    backend.enabled = False
    app = start()
    assert app.chat_input[0].disabled
    app.radio(key="assistant_workspace").set_value("Documents").run(timeout=30)
    assert app.chat_input[0].disabled
    assert app.radio(key="assistant_document_mode").options == ["Search sources"]
    assert backend.posts == []


@pytest.mark.parametrize("answered", [True, False])
def test_experimental_document_answer_and_abstention(backend, answered):
    source = {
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
    result = {
        "question": "When?",
        "mode": "experimental_qa",
        "status": "answered" if answered else "abstained",
        "related_sources": [source],
        "related_sources_notice": "Search results, not verified answers.",
        "answer_notice": "Experimental answer.",
        "corpus_sha256": "e" * 64,
        "index_sha256": "f" * 64,
        "elapsed_ms": 12.0,
        "reader": {
            "model": "reader",
            "revision": "revision",
            "threshold": 3.0,
            "best_margin": 4.0 if answered else 1.0,
        },
    }
    if answered:
        result.update(
            answer="120 sec.",
            answer_span={
                "text": "120 sec.",
                "source": source["source"],
                "source_sha256": source["source_sha256"],
                "chunk_id": source["chunk_id"],
                "char_start": 16,
                "char_end": 24,
                "line_start": 1,
                "line_end": 1,
            },
            citations=[source],
        )
    backend.qa_result = result
    app = start()
    app.radio(key="assistant_workspace").set_value("Documents").run(timeout=30)
    app.radio(key="assistant_document_mode").set_value(
        "Experimental extractive QA"
    ).run(timeout=30)
    submit(app, "When?")
    assert backend.posts == [
        ("/rag/query", {"question": "When?", "mode": "experimental_qa"})
    ]
    assert not app.exception
    # Related evidence is visible in both outcomes, but only an answered result
    # may claim an answer citation.
    assert "Source 1" in [exp.label for exp in app.expander]
    assert ("Answer citation" in [header.value for header in app.subheader]) == answered


def test_retrieved_image_can_be_explicit_context(backend):
    backend.image_rows = [
        {"asset_id": ASSET, "filename": "mountain.jpg", "similarity_score": 0.8}
    ]
    app = start()
    submit(app, "Find mountains")
    with patch("frontend.assistant_views.show_thumbnail") as show:
        app.button(key="assistant_confirm").click().run(timeout=30)
        assert not app.exception
        assert show.call_args.args[1] == ASSET
        picker = next(
            button for button in app.button if button.label == "Use as image context"
        )
        picker.click().run(timeout=30)
        assert not app.exception
    assert app.text_input(key="assistant_asset_id").value == ASSET
    # Context selection never submits another plan or tool.
    assert len(backend.posts) == 2


def test_asset_explorer_handoff_is_not_a_request(backend, monkeypatch):
    monkeypatch.setenv("VAI_API_URL", "http://127.0.0.1:8000")
    app = AppTest.from_file(str(PAGE))
    app.session_state["pending_assistant_asset"] = {
        "backend": "http://127.0.0.1:8000",
        "asset_id": ASSET,
    }
    app.run(timeout=30)
    assert not app.exception
    assert app.text_input(key="assistant_asset_id").value == ASSET
    assert not backend.posts
