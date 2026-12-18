"""Model-free reader tests for null scoring, span offsets and paired metrics."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from visual_asset_intelligence.rag.corpus import build_corpus
from visual_asset_intelligence.rag.extractive_reader import (
    DEFAULT_MARGIN,
    SpanCandidate,
    best_window_span,
    render_reader_answer,
)
from visual_asset_intelligence.rag.grounding import make_passages
from visual_asset_intelligence.rag.reader_metrics import (
    score_reader_case,
    summarize_reader,
    verify_paired_baseline,
)


class SpanTests(unittest.TestCase):
    def test_only_context_tokens_can_form_an_answer(self):
        # CLS and question tokens intentionally outrank some context tokens.
        text = "120 seconds"
        best = best_window_span(
            1,
            text,
            [(0, 0), (0, 4), (0, 0), (0, 3), (4, 11), (0, 0), (0, 0)],
            [None, 0, None, 1, 1, None, None],
            [4, 50, 0, 8, 0, 90, 90],
            [4, 70, 0, 0, 9, 90, 90],
            0,
        )
        self.assertEqual(text[best.start : best.end], "120 seconds")
        self.assertEqual(best.span_score, 17)
        self.assertEqual(best.null_score, 8)
        self.assertEqual(best.margin, 9)

    def test_null_wins_even_with_a_valid_span(self):
        candidate = best_window_span(
            1, "word", [(0, 0), (0, 4)], [None, 1], [6, 2], [6, 2], 0
        )
        self.assertEqual(candidate.margin, -8)

    def test_reject_nonfinite_and_misaligned_logits(self):
        for starts in ([0], [np.nan, 0], [0, np.inf]):
            with self.subTest(starts=starts):
                with self.assertRaises(ValueError):
                    best_window_span(
                        1, "word", [(0, 0), (0, 4)], [None, 1], starts, [0, 0], 0
                    )

    def test_no_context_returns_none(self):
        self.assertIsNone(best_window_span(1, "", [(0, 0)], [None], [0], [0], 0))

    def test_no_cross_special_token_span(self):
        text = "abc xyz"
        candidate = best_window_span(
            1,
            text,
            [(0, 0), (0, 3), (0, 0), (4, 7)],
            [None, 1, None, 1],
            [0, 10, 0, 1],
            [0, 1, 0, 10],
            0,
        )
        self.assertNotEqual(text[candidate.start : candidate.end], text)

    def test_token_length_cap(self):
        text = "a " * 40
        offsets = [(0, 0)] + [(2 * i, 2 * i + 1) for i in range(40)]
        starts = [0, 100] + [0] * 39
        ends = [0] * 40 + [100]
        candidate = best_window_span(
            1, text, offsets, [None] + [1] * 40, starts, ends, 0
        )
        self.assertLessEqual(len(text[candidate.start : candidate.end].split()), 32)


class ReaderContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name)
        (path / "project.md").write_text(
            "# Project\n\nPlans expire after 120 seconds.\n"
            "The database uses PostgreSQL.",
            encoding="utf-8",
        )
        self.corpus = build_corpus(path, ["project.md"])
        self.ranking = [(self.corpus["chunks"][0]["chunk_id"], 0.03)]
        self.passages = make_passages(self.corpus, self.ranking)
        self.context = {"ranking": self.ranking, "passages": self.passages}
        passage = self.passages[0]
        start = passage.text.index("120 seconds")
        self.candidate = SpanCandidate(passage.evidence_id, start, start + 11, 12, 4)
        self.case = {
            "id": "sample",
            "question": "When do plans expire?",
            "answerable": True,
            "source": "project.md",
            "anchor": "Plans expire after 120 seconds.",
            "reference_chunk_ids": [self.ranking[0][0]],
        }

    def render(self, candidates, threshold=DEFAULT_MARGIN):
        return render_reader_answer(
            self.corpus, self.passages, candidates, threshold=threshold
        )

    def test_exact_span_text_offsets_and_evidence(self):
        result = self.render([self.candidate])
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["short_answer"], "120 seconds")
        self.assertEqual(result["answer_span"]["line_start"], 3)
        self.assertEqual(result["answer_span"]["line_end"], 3)
        self.assertIn(self.case["anchor"], result["answer"])
        metrics = score_reader_case(self.case, self.context, result)
        self.assertTrue(metrics["anchor_supported_answer"])
        self.assertTrue(metrics["span_inside_anchor"])
        self.assertTrue(metrics["span_integrity"])

    def test_default_margin_boundary_abstains(self):
        for value in (0, DEFAULT_MARGIN, -2):
            candidate = replace(self.candidate, span_score=4 + value)
            result = self.render([candidate])
            self.assertEqual(result["status"], "abstained")
            self.assertIsNone(result["short_answer"])
            self.assertIsNone(result["answer_span"])
            self.assertEqual(result["citations"], [])

    def test_no_candidate_has_no_answer(self):
        self.assertEqual(self.render([])["status"], "abstained")

    def test_invalid_span_and_duplicate_rejected(self):
        for candidate in (
            replace(self.candidate, evidence_id=99),
            replace(self.candidate, evidence_id=True),
            replace(self.candidate, end=500),
            replace(self.candidate, start=-1),
            replace(self.candidate, null_score=float("nan")),
        ):
            with self.subTest(candidate=candidate):
                with self.assertRaises(ValueError):
                    self.render([candidate])
        with self.assertRaises(ValueError):
            self.render([self.candidate, self.candidate])

    def test_span_tampering_rejected(self):
        result = self.render([self.candidate])
        result["answer_span"]["line_start"] += 1
        with self.assertRaises(ValueError):
            score_reader_case(self.case, self.context, result)

    def test_controls_and_sensitivity_not_confused_with_correct_answers(self):
        answer = self.render([self.candidate])
        abstention = self.render([self.candidate], threshold=9)
        control = {"answerable": False, "reference_chunk_ids": []}
        good = score_reader_case(self.case, self.context, answer)
        wrong = score_reader_case(control, self.context, answer)
        rejected = score_reader_case(control, self.context, abstention)
        self.assertFalse(wrong["correct_control_abstention"])
        self.assertTrue(rejected["correct_control_abstention"])
        report = summarize_reader(
            [
                {"metrics": good, "result": answer},
                {"metrics": rejected, "result": abstention},
            ]
        )
        self.assertEqual(report["anchor_supported_answers"], 1)
        self.assertEqual(report["controls_correct_abstention"], 1)
        self.assertEqual(report["span_integrity_passed"], 2)

    def test_paired_baseline_identity(self):
        row = {
            "id": self.case["id"],
            "question": self.case["question"],
            "retrieved_chunk_ids": [i for i, _ in self.ranking],
            "passage_count": len(self.passages),
        }
        base = {
            "status": "completed",
            "corpus_sha256": "a",
            "benchmark_sha256": "b",
            "index_sha256": "c",
            "top_k": 10,
            "records": [row],
            "summary": {},
        }
        self.assertEqual(verify_paired_baseline(base, base, [self.context]), {})
        for key in ("corpus_sha256", "benchmark_sha256", "index_sha256"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    verify_paired_baseline(base, {**base, key: "x"}, [self.context])


if __name__ == "__main__":
    unittest.main()
