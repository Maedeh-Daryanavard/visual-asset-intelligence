"""Exercise the ranking HTTP contract without retrieval or model loading."""

import copy
import hashlib
import json
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_xai_attribution import make_response

from visual_asset_intelligence.api import xai
from visual_asset_intelligence.schemas.xai import MAX_BODY_BYTES
from visual_asset_intelligence.xai.counterfactual import (
    Goal,
    Scenario,
    find_counterfactual,
    simulate,
)
from visual_asset_intelligence.xai.ranking import audit_response
from visual_asset_intelligence.xai.shapley import explain_shap


def canonical(value):
    return json.loads(json.dumps(value))


class XaiApiTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(xai.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.evidence = make_response()
        self.recommendation = self.evidence.model_dump(mode="json")

    def post(self, operation, **fields):
        return self.client.post(
            f"/xai/ranking/{operation}",
            json={"recommendation": self.recommendation, **fields},
        )

    def test_configuration(self):
        response = self.client.get("/xai/config")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        config = response.json()
        self.assertIs(config["ranking_available"], True)
        self.assertIs(config["visual_lime_available"], False)
        self.assertEqual(config["max_candidates"], 100)
        self.assertEqual(config["max_references"], 20)
        self.assertEqual(
            set(config["operations"]),
            {"attribution", "shap", "what_if", "counterfactual"},
        )

    def test_attribution_matches_pure_audit(self):
        for personalized in (False, True):
            with self.subTest(personalized=personalized):
                evidence = make_response(personalized=personalized)
                self.recommendation = evidence.model_dump(mode="json")
                original = copy.deepcopy(self.recommendation)
                response = self.post("attribution", compare_ranks=[1, 2])
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["operation"], "attribution")
                self.assertEqual(
                    result["evidence_origin"], "client_supplied_recommendation"
                )
                self.assertIs(result["evidence_authenticated"], False)
                encoded = json.dumps(
                    original,
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
                self.assertEqual(
                    result["evidence_sha256"], hashlib.sha256(encoded).hexdigest()
                )
                self.assertEqual(
                    result["result"],
                    canonical(audit_response(evidence, compare_ranks=(1, 2))),
                )
                self.assertEqual(self.recommendation, original)

    def test_shap_what_if_and_counterfactual(self):
        scenario = Scenario(
            weights={
                "retrieval": 0.5,
                "aesthetic": 0.5,
                "context": 0.0,
                "preference": 0.0,
            }
        )
        goal = Goal(asset_rank=2, desired_rank=1)
        cases = [
            (
                "shap",
                {"target_rank": 1, "reference_ranks": [2]},
                explain_shap(self.evidence, target_rank=1, reference_ranks=[2]),
            ),
            (
                "what-if",
                {"scenario": scenario.model_dump(exclude_unset=True)},
                simulate(self.evidence, scenario),
            ),
            (
                "counterfactual",
                {"goal": goal.model_dump()},
                find_counterfactual(self.evidence, goal),
            ),
        ]
        digests = set()
        for route, fields, expected in cases:
            with self.subTest(route=route):
                response = self.post(route, **fields)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                result = response.json()
                self.assertEqual(result["result"], canonical(expected))
                digests.add(result["evidence_sha256"])
        self.assertEqual(len(digests), 1)

    def test_invalid_options(self):
        cases = (
            ("attribution", {"compare_ranks": [1, 1]}),
            ("attribution", {"compare_ranks": [True, 2]}),
            ("attribution", {"input_path": "private.json"}),
            ("shap", {"target_rank": 1, "reference_ranks": [1]}),
            ("shap", {"target_rank": 1, "reference_ranks": [2, 2]}),
            ("shap", {"target_rank": 1, "reference_ranks": [2] * 21}),
            ("what-if", {"scenario": {"weights": {"retrieval": 1.0}}}),
            ("what-if", {"scenario": {"preference_targets": {"Content": 0.2}}}),
            ("counterfactual", {"goal": {"asset_rank": 99, "desired_rank": 1}}),
            ("counterfactual", {"goal": {"asset_rank": 2, "desired_rank": 0}}),
        )
        for route, fields in cases:
            with self.subTest(route=route, fields=fields):
                response = self.post(route, **fields)
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                self.assertNotIn("private.json", response.text)

    def test_tampered_score_rejected(self):
        self.recommendation["results"][0]["recommendation_score"] = 0.0
        self.assertEqual(self.post("attribution").status_code, 422)

    def test_oversized_candidate_list_rejected(self):
        self.recommendation["results"] *= 51
        self.assertEqual(self.post("attribution").status_code, 422)

    def test_body_limit_and_invalid_json(self):
        response = self.client.post(
            "/xai/ranking/attribution", content=b" " * (MAX_BODY_BYTES + 1)
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        response = self.client.post(
            "/xai/ranking/attribution",
            content=b"{invalid",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 422)

    def test_busy_and_release(self):
        self.assertTrue(xai._SLOT.acquire(blocking=False))
        try:
            self.assertEqual(self.post("attribution").status_code, 429)
        finally:
            xai._SLOT.release()
        # A rejected computation must not leak the bounded slot.
        with patch.object(
            xai, "audit_response", side_effect=ValueError("private value")
        ):
            response = self.post("attribution")
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("private value", response.text)
        self.assertEqual(self.post("attribution").status_code, 200)
