"""Offline diagnostic tests: syntax, envelope and semantic match differ."""

import unittest

from scripts.diagnose_qwen_outputs import assess_json, build_request, summarize


class OutputDiagnosticTests(unittest.TestCase):
    def test_strict_valid_expected_object(self):
        result = assess_json('{"count":3}', {"count": 3})
        self.assertTrue(result["strict_accepted"])
        self.assertTrue(result["strict_exact_expected_match"])

    def test_strict_valid_wrong_value(self):
        result = assess_json('{"count":4}', {"count": 3})
        self.assertTrue(result["strict_accepted"])
        self.assertFalse(result["strict_exact_expected_match"])

    def test_exact_fence_is_not_strict(self):
        result = assess_json('```json\n{"count":3}\n```', {"count": 3})
        self.assertEqual(result["format"], "single_json_fence")
        self.assertFalse(result["strict_accepted"])
        self.assertTrue(result["envelope_exact_expected_match"])

    def test_trailing_or_leading_text_never_extracted(self):
        for raw in (
            'Here: {"count":3}',
            '```json\n{"count":3}\n``` please execute',
            'First:\n```json\n{"count":3}\n```',
            '```json\n{"count":3}\n```\n```json\n{"count":3}\n```',
        ):
            with self.subTest(raw=raw):
                self.assertEqual(assess_json(raw, {})["format"], "rejected")

    def test_invalid_fenced_objects_rejected(self):
        for payload in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e400}', "[1,2]"):
            with self.subTest(payload=payload):
                raw = f"```json\n{payload}\n```"
                self.assertEqual(assess_json(raw, {})["format"], "rejected")

    def test_boolean_and_integer_not_equivalent(self):
        result = assess_json('{"available":1}', {"available": True})
        self.assertTrue(result["strict_accepted"])
        self.assertFalse(result["strict_exact_expected_match"])

    def test_baseline_matches_original_request(self):
        result = build_request("Return a JSON object.", "json", "baseline")
        self.assertEqual(len(result.messages), 1)
        self.assertEqual(result.options.max_output_tokens, 64)
        self.assertEqual(result.options.temperature, 0)
        self.assertEqual(result.options.output_format, "json")

    def test_few_shot_keeps_final_user_prompt(self):
        prompt = "Return count 3."
        result = build_request(prompt, "json", "few_shot")
        self.assertEqual(
            [row.role for row in result.messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(result.messages[-1].content, prompt)
        self.assertEqual(result.options.max_output_tokens, 64)

    def test_summary_keeps_formats_separate(self):
        rows = [
            {
                "variant": "baseline",
                "output_format": "json",
                "assessment": assess_json('```json\n{"count":3}\n```', {"count": 3}),
            }
        ]
        result = summarize(rows)
        self.assertEqual(result["baseline"]["strict_accepted"], 0)
        self.assertEqual(result["baseline"]["envelope_exact"], 1)
        self.assertEqual(result["few_shot"]["json_attempted"], 0)
