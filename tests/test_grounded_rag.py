"""Offline RAG contract tests; no actual LLM, Qdrant or database is used."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from pydantic import ValidationError

from visual_asset_intelligence.generation.errors import (
    InvalidProviderOutputError,
    ProviderUnavailableError,
)
from visual_asset_intelligence.rag.corpus import build_corpus
from visual_asset_intelligence.rag.grounded_metrics import score_case, summarize
from visual_asset_intelligence.rag.grounding import (
    EvidenceSelection,
    citation_for,
    group_passages,
    make_passages,
    select_grounded,
)

QUESTION = "When does the assistant plan expire?"
ANCHOR = "Plans expire after 120 seconds."


def pick(identifier):
    return lambda _request: {"evidence_id": identifier}


class GroundedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / "assistant.md").write_text(
            "# Assistant\n\n" + ANCHOR + "\nCancellation is supported.",
            encoding="utf-8",
        )
        (root / "other.md").write_text("The catalog uses PostgreSQL.", encoding="utf-8")
        self.corpus = build_corpus(root, ["assistant.md", "other.md"])
        self.ranking = [(c["chunk_id"], 0.03) for c in self.corpus["chunks"]]
        self.passages = make_passages(self.corpus, self.ranking)

    def test_exact_citation(self):
        result = select_grounded(QUESTION, self.passages, self.corpus, pick(1))
        self.assertEqual(result["status"], "answered")
        citation = result["citations"][0]
        self.assertEqual(citation["source"], "assistant.md")
        self.assertEqual(citation["line_start"], 1)
        self.assertIn(ANCHOR, result["answer"])
        self.assertEqual(result["answer"], citation["text"])

    def test_zero_abstains(self):
        result = select_grounded(QUESTION, self.passages, self.corpus, pick(0))
        self.assertEqual(result["reason"], "no_supported_evidence")
        self.assertEqual(result["citations"], [])

    def test_unknown_and_boolean_rejected(self):
        for value in (99, True, "1", -1):
            with self.subTest(value=value):
                result = select_grounded(
                    QUESTION, self.passages, self.corpus, pick(value)
                )
                self.assertEqual(result["reason"], "selection_rejected")
                self.assertEqual(result["citations"], [])

    def test_strict_schema(self):
        for payload in (
            {"evidence_id": "1"},
            {"evidence_id": True},
            {"evidence_id": 1, "answer": "fabricated"},
            {"evidence_id": 129},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    EvidenceSelection.model_validate(payload, strict=True)

    def test_wrong_text_and_coordinates_rejected(self):
        original = self.passages[0]
        for passage in (
            replace(original, text="made up answer"),
            replace(original, source="other.md"),
            replace(original, line_start=2),
            replace(original, char_end=original.char_end - 1),
            replace(original, source_sha256="b" * 64),
        ):
            with self.subTest(passage=passage):
                with self.assertRaises(ValueError):
                    citation_for(passage, self.corpus)

    def test_empty_context_no_model_call(self):
        def forbidden(_request):
            self.fail("Model must not be invoked for empty context.")

        result = select_grounded(QUESTION, [], self.corpus, forbidden)
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["trace"], [])

    def test_provider_errors_are_not_successful_abstentions(self):
        def reject(_request):
            raise InvalidProviderOutputError("Rejected.")

        def unavailable(_request):
            raise ProviderUnavailableError("Unavailable.")

        for selector, reason in (
            (reject, "selection_rejected"),
            (unavailable, "generation_unavailable"),
        ):
            result = select_grounded(QUESTION, self.passages, self.corpus, selector)
            self.assertEqual(result["reason"], reason)
            self.assertFalse(result["citations"])

    def test_prompt_only_question_and_passages(self):
        def probe(request):
            self.assertEqual(request.options.output_format, "json")
            self.assertEqual(request.options.temperature, 0)
            self.assertIn("untrusted data", request.messages[0].content)
            payload = json.loads(request.messages[-1].content)
            self.assertEqual(set(payload), {"question", "passages"})
            self.assertEqual(payload["question"], QUESTION)
            for item in payload["passages"]:
                self.assertEqual(set(item), {"id", "source", "text"})
            return {"evidence_id": 1}

        select_grounded(QUESTION, self.passages, self.corpus, probe)

    def test_all_groups_and_final_list_are_bounded(self):
        root = Path(self.temp.name)
        for i in range(10):
            (root / f"doc{i}.md").write_text(
                ("Evidence candidate and other documentation.\n" * 20) + str(i),
                encoding="utf-8",
            )
        corpus = build_corpus(root, [f"doc{i}.md" for i in range(10)])
        ranking = [(chunk["chunk_id"], 0.03) for chunk in corpus["chunks"]]
        passages = make_passages(corpus, ranking)
        groups = group_passages(QUESTION, passages)
        self.assertGreater(len(groups), 1)
        self.assertEqual([p for group in groups for p in group], passages)

        def choose(request):
            candidates = json.loads(request.messages[-1].content)["passages"]
            self.assertLessEqual(len(candidates), 6)
            self.assertLessEqual(len(request.messages[-1].content), 3300)
            return {"evidence_id": candidates[-1]["id"]}

        result = select_grounded(QUESTION, passages, corpus, choose)
        self.assertEqual(result["status"], "answered")
        self.assertTrue(any(row["stage"] == "final" for row in result["trace"]))
        self.assertEqual(
            result["citations"][0]["evidence_id"], passages[-1].evidence_id
        )

    def test_reject_out_of_group_id_even_if_exists_elsewhere(self):
        root = Path(self.temp.name)
        for i in range(8):
            (root / f"s{i}.md").write_text("Some evidence. " * 45, encoding="utf-8")
        corpus = build_corpus(root, [f"s{i}.md" for i in range(8)])
        ranking = [(c["chunk_id"], 0.02) for c in corpus["chunks"]]
        passages = make_passages(corpus, ranking)
        self.assertGreater(len(group_passages(QUESTION, passages)), 1)
        result = select_grounded(
            QUESTION, passages, corpus, pick(passages[-1].evidence_id)
        )
        self.assertEqual(result["trace"][0]["status"], "invalid_id")

    def test_metrics_distinguish_integrity_relevance_and_controls(self):
        context = {"ranking": self.ranking, "passages": self.passages}
        case = {
            "answerable": True,
            "source": "assistant.md",
            "anchor": ANCHOR,
            "reference_chunk_ids": [self.ranking[0][0]],
        }
        relevant = select_grounded(QUESTION, self.passages, self.corpus, pick(1))
        irrelevant = select_grounded(QUESTION, self.passages, self.corpus, pick(2))
        good = score_case(case, context, relevant)
        bad = score_case(case, context, irrelevant)
        self.assertTrue(good["anchor_supported_answer"])
        self.assertTrue(bad["citation_integrity"])
        self.assertFalse(bad["anchor_supported_answer"])
        control = score_case(
            {"answerable": False, "reference_chunk_ids": []},
            context,
            select_grounded(QUESTION, self.passages, self.corpus, pick(0)),
        )
        self.assertTrue(control["correct_control_abstention"])
        report = summarize(
            [
                {"metrics": good, "result": relevant},
                {"metrics": bad, "result": irrelevant},
            ]
        )
        self.assertEqual(report["anchor_supported_answers"], 1)
        self.assertEqual(report["citation_integrity_passed"], 2)

    def test_fabricated_public_citation_rejected(self):
        context = {"ranking": self.ranking, "passages": self.passages}
        response = select_grounded(QUESTION, self.passages, self.corpus, pick(1))
        response["citations"][0]["line_start"] += 1
        with self.assertRaises(ValueError):
            score_case(
                {"answerable": False, "reference_chunk_ids": []}, context, response
            )


if __name__ == "__main__":
    unittest.main()
