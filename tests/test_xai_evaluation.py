"""Evaluation tests using the production ranking fixtures."""

import tempfile
import unittest
from pathlib import Path

from test_xai_attribution import make_response

from scripts.evaluate_ranking_xai import run
from visual_asset_intelligence.xai.evaluation import evaluate_ranking


class RankingEvaluationTests(unittest.TestCase):
    def test_standard_and_personalized(self):
        for personalized in (False, True):
            with self.subTest(personalized=personalized):
                response = make_response(personalized=personalized)
                before = response.model_dump_json()
                result = evaluate_ranking(response)
                summary = result["summary"]
                self.assertEqual(summary["shap_targets_passed"], 2)
                self.assertAlmostEqual(summary["shap_max_residual"], 0)
                self.assertEqual(summary["shap_max_order_delta"], 0)
                self.assertEqual(
                    summary["counterfactual_goals"],
                    summary["counterfactual_replay_passed"],
                )
                self.assertGreater(summary["counterfactual_already_satisfied"], 0)
                self.assertGreater(
                    summary["counterfactual_found"]
                    + summary["counterfactual_unreachable"],
                    0,
                )
                if not personalized:
                    self.assertGreater(summary["counterfactual_found"], 0)
                self.assertEqual(response.model_dump_json(), before)

    def test_incompatible_references_and_missing_features(self):
        response = make_response(
            personalized=False, missing_prediction=True, policy="redistribute"
        )
        result = evaluate_ranking(response)["summary"]
        self.assertEqual(result["shap_targets_passed"], 0)
        self.assertEqual(result["shap_targets_no_reference"], 2)
        self.assertEqual(result["counterfactual_unavailable"], 1)

    def test_partial_preferences(self):
        response = make_response(partial=True, preference_policy="available_only")
        result = evaluate_ranking(response)["summary"]
        self.assertEqual(result["shap_targets_no_reference"], 2)
        self.assertGreater(result["counterfactual_unavailable"], 0)

    def test_cli_protects_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "response.json"
            output = Path(tmp) / "report.json"
            source.write_text(make_response().model_dump_json(), encoding="utf-8")
            self.assertEqual(run([source], output)["status"], "passed")
            self.assertTrue(output.exists())
            with self.assertRaises(ValueError):
                run([source], source)
            with self.assertRaises(ValueError):
                run([source, source], output)


if __name__ == "__main__":
    unittest.main()
