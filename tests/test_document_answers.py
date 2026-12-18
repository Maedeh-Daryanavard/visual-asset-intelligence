"""Model-free tests of full-chunk responses and exact source evidence."""

import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from visual_asset_intelligence.rag.corpus import build_corpus
from visual_asset_intelligence.rag.document_answers import (
    document_response,
    full_chunk_context,
    score_source_results,
    source_results,
    verify_same_retrieval,
)
from visual_asset_intelligence.rag.extractive_reader import SpanCandidate
from visual_asset_intelligence.rag.reader_metrics import score_reader_case


class FakeReader:
    def __init__(self, *, margin):
        self.margin = margin
        self.seen = None

    def candidates(self, question, passages, *, batch_size):
        self.seen = (question, passages, batch_size)
        passage = passages[0]
        start = passage.text.index("120 seconds")
        return (
            [SpanCandidate(passage.evidence_id, start, start + 11, 6 + self.margin, 6)],
            {"passages": len(passages)},
        )


class DocumentAnswersTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "assistant.md").write_text(
            "# Assistant\n\n"
            + "A separate overview sentence. " * 18
            + "\nPlans expire after 120 seconds.\n",
            encoding="utf-8",
        )
        (root / "storage.md").write_text(
            "# Storage\n\nDocument indexing uses a vector store.",
            encoding="utf-8",
        )
        self.corpus = build_corpus(root, ["assistant.md", "storage.md"])
        self.ranking = [
            (row["chunk_id"], 0.03 - 0.001 * i)
            for i, row in enumerate(self.corpus["chunks"])
        ]
        self.question = "How long is a plan valid?"
        self.case = {
            "id": "expiry",
            "question": self.question,
            "answerable": True,
            "source": "assistant.md",
            "anchor": "Plans expire after 120 seconds.",
            "reference_chunk_ids": [self.ranking[0][0]],
        }

    def test_release_case_keeps_retrieval_and_answers_separate(self):
        from scripts.evaluate_heldout_documents import evaluate_case

        reader = FakeReader(margin=5)
        row = evaluate_case(self.corpus, self.case, self.ranking, reader)
        self.assertTrue(row["metrics"]["search_only_contract"])
        self.assertTrue(row["metrics"]["citation_integrity"])
        self.assertEqual(row["result"]["short_answer"], "120 seconds")
        self.assertEqual(reader.seen[0], self.question)
        self.assertEqual(row["retrieved_chunk_ids"], [r[0] for r in self.ranking])

    def test_exact_full_chunks_in_rank_order(self):
        context = full_chunk_context(self.corpus, self.ranking)
        excerpts = source_results(self.corpus, context)
        self.assertEqual(len(excerpts), len(self.ranking))
        self.assertGreater(len(excerpts[0]["text"]), 450)
        self.assertEqual(excerpts[0]["text"], self.corpus["chunks"][0]["text"])
        self.assertEqual(excerpts[0]["line_end"], self.corpus["chunks"][0]["line_end"])
        self.assertEqual(
            [x["chunk_id"] for x in excerpts], [x[0] for x in self.ranking]
        )

    def test_search_only_is_not_a_generated_answer(self):
        result, audit, context = document_response(
            self.corpus, self.ranking, self.question
        )
        self.assertEqual(result["status"], "search_results")
        self.assertIsNone(result["answer"])
        self.assertIsNone(result["short_answer"])
        self.assertEqual(result["citations"], [])
        self.assertIsNone(audit)
        self.assertIn("not verified answers", result["related_sources_notice"])
        self.assertTrue(
            score_source_results(self.case, context, result)[
                "reference_in_source_results_at_10"
            ]
        )

    def test_abstention_still_has_search_results_but_no_answer_citations(self):
        result, _, context = document_response(
            self.corpus, self.ranking, self.question, reader=FakeReader(margin=0)
        )
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["citations"], [])
        self.assertIsNone(result["short_answer"])
        self.assertIsNone(result["answer_span"])
        self.assertFalse(score_reader_case(self.case, context, result)["answered"])
        self.assertEqual(len(result["related_sources"]), len(self.ranking))

    def test_supported_span_has_separate_answer_and_related_sources(self):
        reader = FakeReader(margin=8)
        result, _, context = document_response(
            self.corpus, self.ranking, self.question, reader=reader
        )
        self.assertEqual(reader.seen[0], self.question)
        self.assertEqual(reader.seen[1][0].text, self.corpus["chunks"][0]["text"])
        self.assertEqual(result["short_answer"], "120 seconds")
        self.assertEqual(len(result["citations"]), 1)
        self.assertEqual(result["citations"][0], result["related_sources"][0])
        self.assertTrue(
            score_reader_case(self.case, context, result)["span_inside_anchor"]
        )

    def test_unanswerable_is_not_mislabeled_as_evidence_hit(self):
        result, _, context = document_response(
            self.corpus, self.ranking, "An unrelated question"
        )
        metrics = score_source_results({"answerable": False}, context, result)
        self.assertTrue(metrics["source_results_integrity"])
        self.assertIsNone(metrics["reference_in_source_results_at_5"])
        self.assertIsNone(metrics["reference_in_source_results_at_10"])

    def test_invalid_ranks_and_questions_are_rejected(self):
        for ranking in (
            [("unknown", 1.0)],
            self.ranking + self.ranking,
            [(self.ranking[0][0], float("nan"))],
        ):
            with self.subTest(ranking=ranking):
                with self.assertRaises(ValueError):
                    full_chunk_context(self.corpus, ranking)
        with self.assertRaises(ValueError):
            document_response(self.corpus, self.ranking, " ")

    def test_tampered_source_and_ranking_rejected(self):
        context = full_chunk_context(self.corpus, self.ranking)
        first = context["passages"][0]
        for tampered in (
            replace(first, text="False passage"),
            replace(first, retrieval_rank=3),
            replace(first, retrieval_score=9),
        ):
            with self.subTest(tampered=tampered):
                broken = {**context, "passages": [tampered, *context["passages"][1:]]}
                with self.assertRaises(ValueError):
                    source_results(self.corpus, broken)
        result, _, context = document_response(self.corpus, self.ranking, self.question)
        result["related_sources"][0]["text"] = "tampered"
        with self.assertRaises(ValueError):
            score_source_results(self.case, context, result)


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.current = {
            "status": "completed",
            "corpus_sha256": "a",
            "benchmark_sha256": "b",
            "index_sha256": "c",
            "top_k": 10,
            "reader": {
                "model": "reader",
                "revision": "revision",
                "weights_sha256": "weights",
                "reader_version": "v1",
            },
            "default_margin": 3,
            "records": [
                {
                    "id": "expiry",
                    "question": "When?",
                    "retrieved_chunk_ids": ["one", "two"],
                    "passage_count": 2,
                }
            ],
            "summary": {"cases": 1},
            "elapsed_seconds": 10,
        }
        self.previous = deepcopy(self.current)
        self.previous["records"][0]["passage_count"] = 6

    def test_same_ranks_different_passage_counts_allowed(self):
        result = verify_same_retrieval(self.current, self.previous)
        self.assertTrue(result["same_ranked_chunks"])

    def test_incomplete_or_different_reader_and_rankings_not_paired(self):
        for section, key, value in (
            (None, "status", "incomplete"),
            (None, "corpus_sha256", "wrong"),
            (None, "default_margin", 0.0),
            ("reader", "revision", "wrong"),
            ("records", "retrieved_chunk_ids", ["two", "one"]),
        ):
            broken = deepcopy(self.previous)
            if section == "records":
                broken[section][0][key] = value
            elif section is not None:
                broken[section][key] = value
            else:
                broken[key] = value
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    verify_same_retrieval(self.current, broken)


if __name__ == "__main__":
    unittest.main()
