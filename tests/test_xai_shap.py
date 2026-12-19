"""Exact coalitions and real ranking-policy regression tests (CPU-only)."""

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from test_xai_attribution import make_response

from scripts.explain_ranking_shap import explain_file
from visual_asset_intelligence.xai.shapley import exact_shap, explain_shap


class ExactShapTests(unittest.TestCase):
    def test_interaction_with_multiple_references(self):
        # f(x,y)=xy, target=(2,3), background={(0,0),(1,1)}.
        # v(empty)=0.5; v(x)=1; v(y)=1.5; v(x,y)=6.
        result = exact_shap((2, 3), [(0, 0), (1, 1)], lambda x: x[0] * x[1])
        self.assertEqual(result.baseline, 0.5)
        self.assertEqual(result.prediction, 6)
        self.assertEqual(result.values, (2.5, 3.0))
        self.assertEqual(result.residual, 0)
        self.assertEqual(result.coalition_count, 4)

    def test_nonlinear_preference_baseline_not_mean_input(self):
        result = exact_shap((0.5,), [(0.0,), (1.0,)], lambda x: 1 - abs(x[0] - 0.5))
        self.assertEqual(result.baseline, 0.5)
        self.assertEqual(result.values, (0.5,))

    def test_dummy_feature_and_sign(self):
        result = exact_shap((1, 42), [(2, 0), (4, 8)], lambda x: x[0])
        self.assertEqual(result.values, (-2, 0))

    def test_bounds_and_nonfinite(self):
        cases = [
            ((), [()], lambda x: 1),
            ((1,), [], lambda x: 1),
            ((1,), [(1, 2)], lambda x: 1),
            ((math.nan,), [(1,)], lambda x: 1),
            ((1,), [(1,)], lambda x: math.inf),
            ((1,) * 12, [(1,) * 12], sum),
            ((1,), [(1,)] * 21, sum),
        ]
        for target, refs, func in cases:
            with self.subTest(target=target), self.assertRaises(ValueError):
                exact_shap(target, refs, func)


class RankingShapTests(unittest.TestCase):
    def test_standard_score_and_inactive_features(self):
        response = make_response(personalized=False, target_scene=None)
        report = explain_shap(response, target_rank=1, reference_ranks=[2])
        self.assertEqual(
            report["baseline_score"], response.results[1].recommendation_score
        )
        self.assertAlmostEqual(report["reconstructed_score"], report["target"]["score"])
        self.assertIsNone(report["preference"])
        for row in report["criteria"][2:]:
            self.assertFalse(row["active"])
            self.assertEqual(row["shap_value"], 0)
        self.assertAlmostEqual(report["residual"], 0)

    def test_preference_nested_completeness_and_reversal(self):
        response = make_response()
        before = response.model_dump_json()
        first = explain_shap(response, target_rank=1, reference_ranks=[2])
        second = explain_shap(response, target_rank=2, reference_ranks=[1])
        self.assertAlmostEqual(first["score_delta"], -second["score_delta"])
        pref = first["preference"]
        self.assertAlmostEqual(pref["residual"], 0)
        self.assertEqual(len(pref["attributes"]), 2)
        self.assertAlmostEqual(pref["attributes"][0]["shap_value"], (0.2 / 1.5))
        self.assertAlmostEqual(
            pref["sum_attribute_shap_values"], first["criteria"][-1]["shap_value"]
        )
        for left, right in zip(first["criteria"], second["criteria"], strict=True):
            self.assertAlmostEqual(left["shap_value"], -right["shap_value"])
            self.assertAlmostEqual(left["shap_value"], left["closed_form_value"])
        self.assertEqual(response.model_dump_json(), before)

    def test_multi_reference_order_and_baseline(self):
        response = make_response()
        # Add a third candidate with an identical score but distinct identity.
        # The production tie-break keeps the new candidate after rank 2.
        third = response.results[1].model_copy(deep=True)
        third.rank = 3
        third.retrieval_rank = 3
        third.asset_id = "c" * 64
        response.results.append(third)
        response.candidate_count = 3
        response.count = 3
        response.candidates_with_predictions = 3
        one = explain_shap(response, target_rank=2, reference_ranks=[1, 3])
        two = explain_shap(response, target_rank=2, reference_ranks=[3, 1])
        baseline = (
            response.results[0].recommendation_score + third.recommendation_score
        ) / 2
        self.assertEqual(one, two)
        self.assertAlmostEqual(one["baseline_score"], baseline)
        self.assertAlmostEqual(one["residual"], 0)

    def test_incompatible_policy_and_coverage_rejected(self):
        for response in (
            make_response(partial=True),
            make_response(partial=True, preference_policy="available_only"),
            make_response(personalized=False, missing_prediction=True),
        ):
            with (
                self.subTest(response=response),
                self.assertRaisesRegex(ValueError, "incompatible"),
            ):
                explain_shap(response, target_rank=1, reference_ranks=[2])

    def test_invalid_ranks(self):
        for target, references in (
            (1, []),
            (1, [1]),
            (1, [2, 2]),
            (0, [2]),
            (True, [2]),
            (1, [3]),
            (1, [False]),
        ):
            with self.subTest(target=target, refs=references):
                with self.assertRaises(ValueError):
                    explain_shap(
                        make_response(), target_rank=target, reference_ranks=references
                    )

    def test_no_explanation_of_corrupted_score(self):
        response = make_response()
        response.results[0].recommendation_score = 0.999
        with self.assertRaises(ValueError):
            explain_shap(response, target_rank=1, reference_ranks=[2])

    def test_cli_preserves_source_and_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.json"
            output = Path(folder) / "shap.json"
            raw = make_response().model_dump_json().encode()
            source.write_bytes(raw)
            report = explain_file(source, output, target_rank=1, reference_ranks=[2])
            self.assertEqual(report["source_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(json.loads(output.read_text())["status"], "passed")
            with self.assertRaises(ValueError):
                explain_file(source, source, target_rank=1, reference_ranks=[2])
            self.assertEqual(source.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
