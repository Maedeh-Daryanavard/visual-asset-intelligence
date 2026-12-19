"""CPU-only attribution tests against the actual pure ranking functions."""

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.explain_recommendation import explain_file
from visual_asset_intelligence.recommendation.personalized_ranking import (
    rerank_personalized,
)
from visual_asset_intelligence.recommendation.policy_ranking import rerank_with_policy
from visual_asset_intelligence.recommendation.reranking import RankingCandidate
from visual_asset_intelligence.schemas.preferences import PreferenceProfile
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationComponents,
    RecommendationContributions,
    RecommendationRequest,
    RecommendationResponse,
    RecommendationResult,
    RecommendationWeights,
)
from visual_asset_intelligence.xai.ranking import audit_response


def make_response(
    *,
    personalized=True,
    partial=False,
    missing_prediction=False,
    policy="retrieval_only",
    preference_policy="strict",
    target_scene="landscape",
    tie=False,
):
    """Produce real scores from pure production rankers (not mock scores)."""
    candidates = [
        RankingCandidate("a" * 64, "a.jpg", 1, 1 / 61, 0.7, "landscape", 0.9),
        RankingCandidate(
            "b" * 64,
            "b.jpg",
            2,
            1 / (61 if tie else 62),
            None if missing_prediction else (0.7 if tie else 0.6),
            None if missing_prediction else "landscape",
            None if missing_prediction else 0.9,
        ),
    ]
    weights = (
        RecommendationWeights(
            retrieval=0.45, aesthetic=0.20, context=0.15, preference=0.20
        )
        if personalized
        else RecommendationWeights()
    )
    profile = PreferenceProfile(
        name="Synthetic",
        preferences=[
            {"attribute_name": "ColorHarmony", "target": 1.0, "importance": 1.0},
            {"attribute_name": "Symmetry", "target": 1.0, "importance": 0.5},
            {"attribute_name": "Content", "target": 1.0, "importance": 0.0},
        ],
    )
    request = RecommendationRequest(
        retrieval={"query": "mountains", "top_k": 2, "candidate_k": 2},
        top_k=2,
        target_scene=target_scene,
        aesthetic_model_version="test-version",
        weights=weights,
        preference_profile=profile if personalized else None,
        missing_prediction_policy=policy,
        preference_missing_policy=preference_policy,
    )
    rows = []
    matches = {
        "a" * 64: {"ColorHarmony": -1.0, "Symmetry": 0.5},
        "b" * 64: {"ColorHarmony": 1.0, "Symmetry": 1.0},
    }
    if partial:
        del matches["b" * 64]["Symmetry"]
    if missing_prediction:
        matches.pop("b" * 64)

    def common(candidate, rank):
        available = candidate.overall_score is not None
        return {
            "asset_id": candidate.asset_id,
            "filename": candidate.filename,
            "rank": rank,
            "retrieval_rank": candidate.retrieval_rank,
            "retrieval_fusion_score": candidate.fusion_score,
            "aesthetic_prediction_available": available,
            "overall_aesthetic_score": candidate.overall_score,
            "scene_label": candidate.scene_label,
            "scene_confidence": candidate.scene_confidence,
            "aesthetic_model_name": request.aesthetic_model_name if available else None,
            "aesthetic_model_version": (
                request.aesthetic_model_version if available else None
            ),
        }

    if personalized:
        ranked = rerank_personalized(
            candidates,
            attribute_scores=matches,
            profile=profile,
            request=request,
            rrf_k=60,
        )
        excluded = ranked.excluded_count
        for rank, item in enumerate(ranked.results, 1):
            rows.append(
                RecommendationResult(
                    **common(item.candidate, rank),
                    components=item.components,
                    effective_weights=item.effective_weights,
                    contributions=item.contributions,
                    recommendation_score=item.final_score,
                    preference_match=item.preference_match,
                )
            )
    else:
        ranked = rerank_with_policy(
            candidates,
            weights=weights,
            top_k=2,
            target_scene=target_scene,
            policy=policy,
        )
        excluded = len(ranked.excluded)
        for rank, outcome in enumerate(ranked.results, 1):
            item = outcome.ranked
            rows.append(
                RecommendationResult(
                    **common(outcome.candidate, rank),
                    components=RecommendationComponents(
                        retrieval=item.retrieval_score,
                        aesthetic=item.aesthetic_score,
                        context=item.context_score,
                    ),
                    effective_weights=item.effective_weights,
                    contributions=RecommendationContributions(
                        retrieval=item.retrieval_contribution,
                        aesthetic=item.aesthetic_contribution,
                        context=item.context_contribution,
                    ),
                    recommendation_score=item.final_score,
                )
            )
    return RecommendationResponse(
        query="mountains",
        target_scene=request.target_scene,
        requested_weights=request.weights,
        personalization_active=personalized,
        preference_missing_policy=request.preference_missing_policy,
        aesthetic_model_name=request.aesthetic_model_name,
        aesthetic_model_version=request.aesthetic_model_version,
        missing_prediction_policy=request.missing_prediction_policy,
        candidate_count=len(candidates),
        candidates_with_predictions=1 if missing_prediction else 2,
        candidates_without_predictions=1 if missing_prediction else 0,
        excluded_candidates=excluded,
        count=len(rows),
        results=rows,
    )


class RankingAttributionTests(unittest.TestCase):
    def assert_reconstructed(self, report):
        for asset in report["assets"]:
            self.assertAlmostEqual(
                math.fsum(row["contribution"] for row in asset["criteria"]),
                asset["score"],
            )
            self.assertAlmostEqual(
                math.fsum(row["ranking_contribution"] for row in asset["attributes"]),
                asset["criteria"][-1]["contribution"],
            )
        comparison = report["comparison"]
        if comparison is not None:
            self.assertAlmostEqual(
                math.fsum(row["delta"] for row in comparison["criterion_deltas"]),
                comparison["score_delta"],
            )
            self.assertAlmostEqual(
                math.fsum(row["delta"] for row in comparison["attribute_deltas"]),
                comparison["criterion_deltas"][-1]["delta"],
            )

    def test_standard_ranking(self):
        report = audit_response(make_response(personalized=False))
        self.assertEqual(report["audited_results"], 2)
        self.assertEqual(report["assets"][0]["attributes"], ())
        self.assert_reconstructed(report)

    def test_personalization_and_known_attribute_weight(self):
        response = make_response()
        report = audit_response(response)
        self.assertEqual(report["assets"][0]["filename"], "b.jpg")
        first = report["assets"][0]
        self.assertAlmostEqual(first["preference_score"], 1.0)
        self.assertEqual(len(first["attributes"]), 2)
        self.assertAlmostEqual(
            first["attributes"][0]["ranking_contribution"], 0.2 / 1.5
        )
        self.assertAlmostEqual(
            first["attributes"][1]["ranking_contribution"], 0.2 * 0.5 / 1.5
        )
        self.assertEqual(first["attributes"][0]["gap_to_target"], 0.0)
        self.assert_reconstructed(report)

    def test_pair_reversal_and_no_mutation(self):
        response = make_response()
        before = response.model_dump_json()
        left = audit_response(response)["comparison"]
        right = audit_response(response, compare_ranks=(2, 1))["comparison"]
        self.assertAlmostEqual(left["score_delta"], -right["score_delta"])
        pairs = zip(left["criterion_deltas"], right["criterion_deltas"], strict=True)
        for a, b in pairs:
            self.assertAlmostEqual(a["delta"], -b["delta"])
        self.assertEqual(response.model_dump_json(), before)

    def test_disabled_context_not_missing(self):
        report = audit_response(make_response(target_scene=None))
        for asset in report["assets"]:
            self.assertFalse(asset["criteria"][2]["active"])
            self.assertIsNone(asset["criteria"][2]["score"])
            self.assertNotIn("context", asset["missing_components"])
        self.assert_reconstructed(report)

    def test_available_only_renormalizes_preference_weights(self):
        report = audit_response(
            make_response(partial=True, preference_policy="available_only")
        )
        asset = next(row for row in report["assets"] if row["filename"] == "b.jpg")
        self.assertAlmostEqual(asset["preference_coverage"], 2 / 3)
        self.assertEqual(asset["preference_missing_attributes"], ("Symmetry",))
        alpha = asset["attributes"][0]["effective_attribute_weight"]
        self.assertAlmostEqual(alpha, 0.2)
        self.assertEqual(asset["attributes"][1]["effective_attribute_weight"], 0.0)
        self.assertIsNone(asset["attributes"][1]["normalized_score"])
        self.assert_reconstructed(report)

    def test_strict_missing_policy_modes(self):
        for policy in ("retrieval_only", "redistribute", "exclude"):
            with self.subTest(policy=policy):
                report = audit_response(make_response(partial=True, policy=policy))
                if policy == "exclude":
                    self.assertEqual(report["audited_results"], 1)
                    self.assertIsNone(report["comparison"])
                else:
                    asset = next(
                        row for row in report["assets"] if row["filename"] == "b.jpg"
                    )
                    self.assertIsNone(asset["preference_score"])
                    self.assertIn("preference", asset["missing_components"])
                    self.assertFalse(asset["criteria"][-1]["active"])
                    self.assertEqual(
                        asset["decision_reason"],
                        "retrieval_only_fallback"
                        if policy == "retrieval_only"
                        else "weights_redistributed",
                    )
                self.assert_reconstructed(report)

    def test_missing_predictions(self):
        for personalized in (True, False):
            for policy in ("retrieval_only", "redistribute", "exclude"):
                with self.subTest(personalized=personalized, policy=policy):
                    report = audit_response(
                        make_response(
                            personalized=personalized,
                            missing_prediction=True,
                            policy=policy,
                        )
                    )
                    self.assert_reconstructed(report)

    def test_exact_tie(self):
        report = audit_response(make_response(personalized=False, tie=True))
        self.assertEqual(report["comparison"]["score_delta"], 0)
        self.assertEqual(
            report["comparison"]["ordering_basis"], "retrieval_rank_tie_break"
        )

    def test_empty_results(self):
        response = make_response()
        response.results = []
        response.count = 0
        report = audit_response(response)
        self.assertEqual(report["audited_results"], 0)
        self.assertIsNone(report["comparison"])

    def test_invalid_comparison_ranks(self):
        for pair in ((1, 1), (0, 1), (1, 3), (True, 2)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                audit_response(make_response(), compare_ranks=pair)

    def test_corrupted_recorded_evidence(self):
        changes = (
            lambda r: setattr(r.results[0].contributions, "preference", 0.0),
            lambda r: setattr(r.results[0].effective_weights, "retrieval", 0.9),
            lambda r: setattr(r.results[0], "recommendation_score", 0.99),
            lambda r: setattr(r.results[0].components, "context", 0.0),
            lambda r: setattr(r.results[0].preference_match, "coverage", 0.2),
            lambda r: setattr(
                r.results[0].preference_match.matches[0], "normalized_score", 0.1
            ),
            lambda r: setattr(r.results[0], "aesthetic_model_version", "other"),
            lambda r: setattr(r.results[0], "rank", 3),
            lambda r: setattr(r.results[1], "asset_id", r.results[0].asset_id),
            lambda r: setattr(
                r.results[1], "retrieval_rank", r.results[0].retrieval_rank
            ),
            lambda r: setattr(r, "count", 1),
        )
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                response = make_response()
                change(response)
                with self.assertRaises(ValueError):
                    audit_response(response)

    def test_cli_writes_hash_preserves_input_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "recommendation.json"
            target = Path(directory) / "attribution.json"
            data = make_response().model_dump_json().encode("utf-8")
            source.write_bytes(data)
            report = explain_file(source, target, (1, 2))
            self.assertEqual(report["source_sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(json.loads(target.read_text())["status"], "passed")
            self.assertEqual(source.read_bytes(), data)
            with self.assertRaises(ValueError):
                explain_file(source, source)
            self.assertEqual(source.read_bytes(), data)

    def test_cli_rejects_duplicate_key_and_no_report(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "duplicate.json"
            target = Path(directory) / "attribution.json"
            source.write_text('{"count": 1, "count": 2}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                explain_file(source, target)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
