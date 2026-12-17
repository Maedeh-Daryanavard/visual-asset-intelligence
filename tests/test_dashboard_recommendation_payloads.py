"""Contract checks for the dashboard's recommendation and profile requests."""

import unittest
from uuid import uuid4

from frontend.recommendation_payloads import (
    build_profile_payload,
    build_recommendation_payload,
    request_identity,
    validate_asset_id,
)
from visual_asset_intelligence.schemas.recommendation import RecommendationRequest


class DashboardRecommendationTests(unittest.TestCase):
    def setUp(self):
        self.asset = "a" * 64
        self.options = {
            "mode": "text",
            "query": "sunset",
            "model_name": "scene-aware-vit",
            "model_version": "test-version",
            "weights": {"retrieval": 0.6, "aesthetic": 0.4},
        }
        self.preferences = [
            {"attribute_name": "ColorHarmony", "target": 0.8, "importance": 1.0}
        ]

    def build(self, **overrides):
        return build_recommendation_payload(**(self.options | overrides))

    def test_text(self):
        data = self.build()
        validated = RecommendationRequest.model_validate(data)
        self.assertEqual(validated.retrieval.query, "sunset")
        self.assertIsNone(validated.retrieval.asset_id)
        self.assertEqual(validated.retrieval.visual_weight, 0)
        self.assertEqual(validated.retrieval.semantic_weight, 1)
        self.assertEqual(validated.aesthetic_model_version, "test-version")

    def test_indexed(self):
        data = self.build(mode="indexed_image", asset_id=self.asset)
        self.assertEqual(data["retrieval"]["asset_id"], self.asset)
        self.assertNotIn("query", data["retrieval"])
        self.assertEqual(data["retrieval"]["visual_weight"], 1)

    def test_hybrid(self):
        data = self.build(
            mode="hybrid",
            asset_id=self.asset,
            visual_weight=0.25,
            filters={"orientation": "portrait"},
        )
        self.assertEqual(data["retrieval"]["semantic_weight"], 0.75)
        self.assertEqual(data["retrieval"]["filters"], {"orientation": "portrait"})

    def test_invalid_asset(self):
        with self.assertRaises(ValueError):
            validate_asset_id("../profiles")

    def test_missing_query(self):
        with self.assertRaises(ValueError):
            self.build(query=" ")

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.build(top_k=20, retrieval_top_k=15)

    def test_invalid_candidate_pool(self):
        with self.assertRaises(ValueError):
            self.build(retrieval_top_k=30, candidate_k=20)

    def test_inline_profile(self):
        profile = build_profile_payload("Color", self.preferences)
        data = self.build(
            profile=profile, weights={"retrieval": 0.5, "preference": 0.5}
        )
        self.assertEqual(data["preference_profile"]["name"], "Color")
        self.assertNotIn("preference_profile_id", data)

    def test_stored_profile(self):
        profile_id = str(uuid4())
        data = self.build(
            profile_id=profile_id, weights={"retrieval": 0.5, "preference": 0.5}
        )
        self.assertEqual(data["preference_profile_id"], profile_id)
        self.assertNotIn("preference_profile", data)

    def test_conflicting_profiles(self):
        with self.assertRaises(ValueError):
            self.build(
                profile=build_profile_payload("Color", self.preferences),
                profile_id=str(uuid4()),
            )

    def test_preference_without_profile(self):
        with self.assertRaises(ValueError):
            self.build(weights={"retrieval": 0.5, "preference": 0.5})

    def test_zero_importance(self):
        with self.assertRaises(ValueError):
            build_profile_payload("Invalid", [self.preferences[0] | {"importance": 0}])

    def test_duplicate_attributes(self):
        with self.assertRaises(ValueError):
            build_profile_payload("Invalid", self.preferences * 2)

    def test_blank_profile_name(self):
        with self.assertRaises(ValueError):
            build_profile_payload("  ", self.preferences)

    def test_signature_invalidation(self):
        data = self.build()
        self.assertEqual(request_identity(data), request_identity(data))
        self.assertNotEqual(
            request_identity(data), request_identity(self.build(query="night"))
        )
        self.assertNotEqual(
            request_identity(data, "first"), request_identity(data, "second")
        )
