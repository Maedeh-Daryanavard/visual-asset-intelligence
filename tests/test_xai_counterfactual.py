"""Counterfactual tests against recorded and production ranking calculations."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from test_xai_attribution import make_response

from scripts.explain_counterfactual import explain_file
from visual_asset_intelligence.recommendation.personalized_ranking import (
    rerank_personalized,
)
from visual_asset_intelligence.recommendation.personalized_scoring import (
    calculate_personalized_score,
)
from visual_asset_intelligence.recommendation.reranking import RankingCandidate
from visual_asset_intelligence.schemas.preferences import PreferenceProfile
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
    RecommendationWeights,
)
from visual_asset_intelligence.xai.counterfactual import (
    AssetHypothesis,
    Goal,
    Scenario,
    find_counterfactual,
    simulate,
)


class ScenarioTests(unittest.TestCase):
    def test_baseline_parity_and_no_mutation(self):
        for response in (
            make_response(),
            make_response(personalized=False),
            make_response(partial=True),
            make_response(partial=True, preference_policy="available_only"),
            make_response(missing_prediction=True, policy="redistribute"),
            make_response(personalized=False, tie=True),
        ):
            with self.subTest(response=response):
                before = response.model_dump_json()
                result = simulate(response, Scenario())
                self.assertAlmostEqual(result["baseline_max_score_residual"], 0)
                for row in result["results"]:
                    self.assertEqual(row["rank"], row["original_rank"])
                    self.assertAlmostEqual(row["score_delta"], 0)
                self.assertEqual(response.model_dump_json(), before)

    def test_weight_and_profile_changes_match_production(self):
        response = make_response()
        weights = {
            "retrieval": 0.2,
            "aesthetic": 0.4,
            "context": 0.1,
            "preference": 0.3,
        }
        scenario = Scenario(
            weights=weights,
            target_scene=None,
            preference_targets={"ColorHarmony": 0.0, "Symmetry": 0.5},
            hypotheses=[AssetHypothesis(rank=2, aesthetic=0.85)],
        )
        actual = simulate(response, scenario)
        profile = PreferenceProfile(
            name="Updated",
            preferences=[
                {"attribute_name": "ColorHarmony", "target": 0.0, "importance": 1.0},
                {"attribute_name": "Symmetry", "target": 0.5, "importance": 0.5},
            ],
        )
        request = RecommendationRequest(
            retrieval={"query": "mountains", "top_k": 2, "candidate_k": 2},
            top_k=2,
            weights=RecommendationWeights(**weights),
            target_scene=None,
            aesthetic_model_version="test-version",
            missing_prediction_policy="retrieval_only",
            preference_profile=profile,
        )
        candidates = [
            RankingCandidate("a" * 64, "a.jpg", 1, 1 / 61, 0.85, "landscape", 0.9),
            RankingCandidate("b" * 64, "b.jpg", 2, 1 / 62, 0.6, "landscape", 0.9),
        ]
        expected = rerank_personalized(
            candidates,
            attribute_scores={
                "a" * 64: {"ColorHarmony": -1.0, "Symmetry": 0.5},
                "b" * 64: {"ColorHarmony": 1.0, "Symmetry": 1.0},
            },
            profile=profile,
            request=request,
            rrf_k=60,
        )
        for row, production in zip(actual["results"], expected.results, strict=True):
            self.assertEqual(row["asset_id"], production.candidate.asset_id)
            self.assertAlmostEqual(row["score"], production.final_score)
            self.assertEqual(
                row["effective_weights"], production.effective_weights.model_dump()
            )
        self.assertEqual(actual["results"][0]["original_rank"], 2)

    def test_scope_and_explicit_scene_null(self):
        response = make_response()
        response.candidate_count = response.candidates_with_predictions = 20
        report = simulate(response, Scenario(target_scene=None))
        self.assertEqual(report["unobserved_candidate_count"], 18)
        self.assertEqual(report["simulated_candidate_count"], 2)
        self.assertIsNone(report["target_scene"])
        self.assertIsNone(report["results"][0]["components"]["context"])

    def test_new_exclusion_is_not_given_a_rank(self):
        # Both candidates were included with redistribution; changing criteria
        # can exclude the candidate with no usable positively weighted scores.
        response = make_response(
            personalized=False, missing_prediction=True, policy="redistribute"
        )
        report = simulate(
            response,
            Scenario(
                weights={
                    "retrieval": 0,
                    "aesthetic": 1,
                    "context": 0,
                    "preference": 0,
                }
            ),
        )
        self.assertEqual(report["excluded_count"], 1)
        self.assertIsNone(report["results"][-1]["rank"])
        self.assertIsNone(report["results"][-1]["score"])

    def test_preference_deactivation_and_normalized_attribute_override(self):
        response = make_response()
        result = simulate(
            response,
            Scenario(
                hypotheses=[
                    AssetHypothesis(
                        rank=2, aesthetic=0.8, attributes={"ColorHarmony": 1.0}
                    ),
                ]
            ),
        )
        self.assertEqual(result["results"][0]["original_rank"], 2)
        disabled = simulate(
            response,
            Scenario(
                weights={
                    "retrieval": 0.5,
                    "aesthetic": 0.5,
                    "context": 0,
                    "preference": 0,
                }
            ),
        )
        self.assertTrue(
            all(row["components"]["preference"] is None for row in disabled["results"])
        )

    def test_reject_incomplete_uncaptured_and_missing_interventions(self):
        invalid = (
            (make_response(), Scenario(weights={"retrieval": 1})),
            (make_response(), Scenario(preference_targets={"Content": 0.5})),
            (
                make_response(personalized=False),
                Scenario(
                    weights={
                        "retrieval": 0,
                        "aesthetic": 0,
                        "context": 0,
                        "preference": 1,
                    }
                ),
            ),
            (make_response(), Scenario(hypotheses=[AssetHypothesis(rank=3)])),
            (
                make_response(),
                Scenario(
                    hypotheses=[
                        AssetHypothesis(rank=1),
                        AssetHypothesis(rank=1),
                    ]
                ),
            ),
            (
                make_response(personalized=False, missing_prediction=True),
                Scenario(hypotheses=[AssetHypothesis(rank=1, aesthetic=0.8)]),
            ),
            (
                make_response(),
                Scenario(
                    hypotheses=[
                        AssetHypothesis(rank=1, attributes={"Content": 0.5}),
                    ]
                ),
            ),
        )
        for response, scenario in invalid:
            with self.subTest(scenario=scenario), self.assertRaises(ValueError):
                simulate(response, scenario)


class GoalTests(unittest.TestCase):
    def test_found_and_previous_point_fails(self):
        response = make_response(personalized=False)
        goal = Goal(asset_rank=2, desired_rank=1, feature="aesthetic")
        result = find_counterfactual(response, goal)
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["minimum_steps"], 139)
        self.assertAlmostEqual(result["hypothetical_feature_value"], 0.739)
        self.assertEqual(result["counterfactual"]["rank"], 1)
        self.assertEqual(result["previous_grid_point"]["rank"], 2)
        for key in ("hypothetical_feature_value",):
            scenario = Scenario(
                hypotheses=[
                    AssetHypothesis(rank=2, aesthetic=result[key]),
                ]
            )
            row = simulate(response, scenario)["results"][0]
            self.assertEqual(row["original_rank"], 2)
            self.assertAlmostEqual(row["score"], result["counterfactual"]["score"])

    def test_unreachable_and_already_satisfied(self):
        response = make_response()
        no = find_counterfactual(response, Goal(asset_rank=2, desired_rank=1))
        self.assertEqual(no["status"], "unreachable")
        self.assertIsNone(no["normalized_change"])
        self.assertEqual(no["endpoint_rank"], 2)
        yes = find_counterfactual(response, Goal(asset_rank=1, desired_rank=1))
        self.assertEqual(yes["status"], "already_satisfied")
        self.assertEqual(yes["normalized_change"], 0)

    def test_preference_counterfactual(self):
        response = make_response()
        # The original synthetic candidate cannot reach #1 from ColorHarmony
        # alone. Produce a second consistent candidate using the production
        # score function and a slightly higher existing aesthetic prediction.
        original = find_counterfactual(
            response, Goal(asset_rank=2, desired_rank=1, feature="ColorHarmony")
        )
        self.assertEqual(original["status"], "unreachable")
        item = response.results[1]
        item.overall_aesthetic_score = 0.8
        item.components.aesthetic = 0.8
        score = calculate_personalized_score(
            retrieval_score=item.components.retrieval,
            aesthetic_score=item.components.aesthetic,
            context_score=item.components.context,
            preference_score=item.components.preference,
            weights=item.effective_weights,
        )
        item.recommendation_score = score.final_score
        item.contributions.aesthetic = score.aesthetic_contribution
        result = find_counterfactual(
            response, Goal(asset_rank=2, desired_rank=1, feature="ColorHarmony")
        )
        self.assertEqual(result["status"], "found")
        self.assertGreater(result["normalized_change"], 0)
        self.assertEqual(result["previous_grid_point"]["rank"], 2)
        self.assertEqual(result["counterfactual"]["rank"], 1)

    def test_equal_score_tie_break_requires_grid_increase(self):
        response = make_response(personalized=False, tie=True)
        result = find_counterfactual(response, Goal(asset_rank=2, desired_rank=1))
        self.assertEqual(result["minimum_steps"], 1)
        self.assertEqual(result["previous_grid_point"]["rank"], 2)

    def test_missing_and_out_of_scope_goal(self):
        for goal in (
            Goal(asset_rank=3, desired_rank=1),
            Goal(asset_rank=2, desired_rank=3),
            Goal(asset_rank=2, desired_rank=1, feature="Content"),
        ):
            with self.subTest(goal=goal), self.assertRaises(ValueError):
                find_counterfactual(make_response(), goal)

    def test_file_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.json"
            scenario = Path(folder) / "scenario.json"
            output = Path(folder) / "report.json"
            source.write_text(make_response().model_dump_json(), encoding="utf-8")
            scenario.write_text('{"target_scene": null}', encoding="utf-8")
            raw = source.read_bytes()
            report = explain_file(
                source,
                output,
                scenario_path=scenario,
                goal=Goal(asset_rank=2, desired_rank=1),
            )
            self.assertEqual(report["source_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(
                json.loads(output.read_text())["goal"]["status"], "unreachable"
            )
            with self.assertRaises(ValueError):
                explain_file(source, scenario, scenario_path=scenario)
            self.assertEqual(source.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
