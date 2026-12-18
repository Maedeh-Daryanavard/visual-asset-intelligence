"""Model-free API, runtime and citation validation; no database or downloads."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from visual_asset_intelligence.api.document_rag import router
from visual_asset_intelligence.rag import api_runtime as runtime
from visual_asset_intelligence.rag.corpus import build_corpus, write_json
from visual_asset_intelligence.rag.extractive_reader import (
    SpanCandidate,
    render_reader_answer,
)
from visual_asset_intelligence.rag.grounding import make_passages
from visual_asset_intelligence.schemas.document_rag import RagQuery, RagResponse

ENABLED = {
    "VAI_RAG_ENABLED": "1",
    "VAI_RAG_EXPERIMENTAL_QA": "1",
    "HF_HUB_OFFLINE": "1",
}


class RagReleaseSettingsTests(unittest.TestCase):
    def test_release_artifact_default_and_explicit_override(self):
        default = runtime.RagSettings.from_env({})
        self.assertFalse(default.enabled)
        self.assertFalse(default.experimental_qa_enabled)
        self.assertEqual(default.artifact_dir, Path("outputs/evaluation/rag_v030"))
        configured = runtime.RagSettings.from_env(
            {**ENABLED, "VAI_RAG_ARTIFACT_DIR": "outputs/custom_documents"}
        )
        self.assertEqual(configured.artifact_dir, Path("outputs/custom_documents"))


class RagAPITests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "docs").mkdir()
        (root / "docs/assistant.md").write_text(
            "# Assistant\n\nPlans expire after 120 seconds.\n",
            encoding="utf-8",
        )
        write_json(root / "docs/rag_sources.json", {"sources": ["docs/assistant.md"]})
        self.artifacts = root / "rag"
        (self.artifacts / "document_vector_store").mkdir(parents=True)
        self.corpus = build_corpus(root, ["docs/assistant.md"])
        write_json(self.artifacts / "corpus.json", self.corpus)
        self.settings = runtime.RagSettings(True, True, self.artifacts, root, 4)
        rank = [(self.corpus["chunks"][0]["chunk_id"], 0.03)]
        self.context = {
            "ranking": rank,
            "passages": make_passages(self.corpus, rank),
        }
        self.retrieval = patch.object(
            runtime, "_retrieve", return_value=(self.context, "b" * 64)
        )
        self.retrieve = self.retrieval.start()
        self.addCleanup(self.retrieval.stop)
        self.settings_patch = patch.object(
            runtime.RagSettings, "from_env", return_value=self.settings
        )
        self.settings_call = self.settings_patch.start()
        self.addCleanup(self.settings_patch.stop)
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_default_search_never_loads_reader(self):
        with patch.object(runtime, "_read_answer") as reader:
            r = self.client.post("/rag/query", json={"question": "When?"})
            reader.assert_not_called()
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers["Cache-Control"], "no-store")
        body = r.json()
        self.assertEqual(body["status"], "search_results")
        self.assertIsNone(body["answer"])
        self.assertIsNone(body["reader"])
        self.assertEqual(body["citations"], [])
        self.assertEqual(body["related_sources"][0]["source"], "docs/assistant.md")
        self.assertIn("120 seconds", body["related_sources"][0]["text"])
        self.assertIn("not verified answers", body["related_sources_notice"])

    def test_config_no_inference(self):
        response = self.client.get("/rag/config")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertTrue(response.json()["enabled"])
        self.assertTrue(response.json()["experimental_qa_enabled"])
        self.assertEqual(response.json()["default_mode"], "search")
        self.retrieve.assert_not_called()

    def test_disabled_and_experimental_gate(self):
        for enabled, experimental, mode in (
            (False, False, "search"),
            (True, False, "experimental_qa"),
        ):
            self.settings_call.return_value = runtime.RagSettings(
                enabled, experimental, self.artifacts, self.settings.root, 4
            )
            response = self.client.post(
                "/rag/query", json={"question": "When?", "mode": mode}
            )
            self.assertEqual(response.status_code, 503)
        self.retrieve.assert_not_called()

    def test_invalid_requests_never_reach_retrieval(self):
        for payload in (
            {"question": ""},
            {"question": "  "},
            {"question": "x" * 513},
            {"question": 123},
            {"question": "x\u0000y"},
            {"question": "q", "mode": "generate"},
            {"question": "q", "model": "another-model"},
            {"question": "q", "artifact_dir": "../other"},
            {"question": "q", "top_k": 100},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(
                    self.client.post("/rag/query", json=payload).status_code, 422
                )
        self.retrieve.assert_not_called()

    def reader_result(self, margin):
        passage = self.context["passages"][0]
        start = passage.text.index("120 seconds")
        candidate = SpanCandidate(passage.evidence_id, start, start + 11, 6 + margin, 6)
        result = render_reader_answer(
            self.corpus, self.context["passages"], [candidate]
        )
        return result, {
            "model": "local-reader",
            "revision": "test",
            "threshold": result["reader"]["threshold"],
            "best_margin": result["reader"]["best_margin"],
        }

    def qa(self, margin):
        with patch.object(
            runtime, "_read_answer", return_value=self.reader_result(margin)
        ):
            response = self.client.post(
                "/rag/query",
                json={"question": "When?", "mode": "experimental_qa"},
            )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_experimental_answer_contains_exact_citation(self):
        result = self.qa(5)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["answer"], "120 seconds")
        self.assertEqual(result["answer_span"]["text"], result["answer"])
        self.assertEqual(len(result["citations"]), 1)
        self.assertIn("not guaranteed", result["answer_notice"])

    def test_experimental_abstention_does_not_promote_source_to_answer(self):
        result = self.qa(0)
        self.assertEqual(result["status"], "abstained")
        self.assertIsNone(result["answer"])
        self.assertIsNone(result["answer_span"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(len(result["related_sources"]), 1)
        self.assertIn("Inspect the retrieved", result["answer_notice"])

    def test_tampered_answer_rejected(self):
        result = self.qa(5)
        result["answer_span"]["char_end"] += 1
        with self.assertRaises(ValidationError):
            RagResponse.model_validate(result)

    def test_stale_corpus_rejected_before_retrieval(self):
        path = self.settings.root / "docs/assistant.md"
        path.write_text("changed documentation", encoding="utf-8")
        response = self.client.post("/rag/query", json={"question": "When?"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(str(path), response.text)
        self.retrieve.assert_not_called()

    def test_missing_storage_not_created(self):
        (self.artifacts / "document_vector_store").rmdir()
        response = self.client.post("/rag/query", json={"question": "When?"})
        self.assertEqual(response.status_code, 503)
        self.assertFalse((self.artifacts / "document_vector_store").exists())
        self.retrieve.assert_not_called()

    def test_busy_rejected_and_lock_released_on_error(self):
        self.assertTrue(runtime._QUERY_LOCK.acquire(blocking=False))
        try:
            r = self.client.post("/rag/query", json={"question": "When?"})
            self.assertEqual(r.status_code, 429)
        finally:
            runtime._QUERY_LOCK.release()
        self.retrieve.side_effect = RuntimeError("private path /secret")
        r = self.client.post("/rag/query", json={"question": "When?"})
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("secret", r.text)
        self.retrieve.side_effect = None
        r = self.client.post("/rag/query", json={"question": "When?"})
        self.assertEqual(r.status_code, 200)

    def test_reader_specific_input_limit(self):
        with patch.object(
            runtime, "_read_answer", side_effect=runtime.RagQuestionError("limit")
        ):
            response = self.client.post(
                "/rag/query",
                json={"question": "When?", "mode": "experimental_qa"},
            )
            self.assertEqual(response.status_code, 422)

    def test_query_runtime_does_not_need_benchmark(self):
        self.assertFalse((self.artifacts / "benchmark.json").exists())
        self.assertEqual(
            runtime.query_documents(self.settings, RagQuery(question="q")).status,
            "search_results",
        )


class SettingsTests(unittest.TestCase):
    def test_defaults_are_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = runtime.RagSettings.from_env()
        self.assertFalse(settings.enabled)
        self.assertFalse(settings.experimental_qa_enabled)
        self.assertFalse(settings.configuration().enabled)

    def test_enabled_and_offline_required(self):
        with self.assertRaises(runtime.RagConfigurationError):
            runtime.RagSettings.from_env({"VAI_RAG_ENABLED": "1"})
        settings = runtime.RagSettings.from_env(ENABLED)
        self.assertTrue(settings.enabled)
        self.assertTrue(settings.experimental_qa_enabled)

    def test_bad_flags_and_threads_rejected(self):
        for env in (
            {"VAI_RAG_ENABLED": "yes"},
            {"VAI_RAG_EXPERIMENTAL_QA": "true"},
            {"VAI_RAG_THREADS": "99"},
        ):
            with self.subTest(env=env):
                with self.assertRaises(runtime.RagConfigurationError):
                    runtime.RagSettings.from_env(env)


if __name__ == "__main__":
    unittest.main()
