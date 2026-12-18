"""Test trusted service binding and bounded public evidence without models or DB."""

import json
import unittest
from datetime import datetime, timezone
from unittest.mock import Mock

from visual_asset_intelligence.agent.errors import (
    ToolArgumentsError,
    ToolExecutionError,
)
from visual_asset_intelligence.agent.live_tools import (
    AESTHETIC_MODEL,
    CLIP_MODEL,
    DINO_MODEL,
    build_tool_registry,
)
from visual_asset_intelligence.agent.tool_registry import TOOL_CATALOG
from visual_asset_intelligence.core.exceptions import AssetNotFoundError
from visual_asset_intelligence.schemas.aesthetics import (
    AestheticPrediction,
    AttributePrediction,
    ScenePrediction,
)
from visual_asset_intelligence.schemas.agent_tools import ToolCall
from visual_asset_intelligence.schemas.asset_browser import AssetSummary
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationComponents,
    RecommendationContributions,
    RecommendationResponse,
    RecommendationResult,
    RecommendationWeights,
)
from visual_asset_intelligence.schemas.retrieval import SearchResponse, SearchResult
from visual_asset_intelligence.schemas.semantic_search import TextSearchResponse
from visual_asset_intelligence.schemas.visual_metadata_api import VisualMetadataSummary

ASSET = "a" * 64
OTHER = "b" * 64
VERSION = "sha256-example-version"
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def asset():
    return AssetSummary(
        asset_id=ASSET,
        filename="photo.jpg",
        file_size_bytes=100,
        width=100,
        height=50,
        image_format="JPEG",
        color_mode="RGB",
        aspect_ratio=2,
        ingested_at=NOW,
    )


def prediction():
    return AestheticPrediction(
        asset_id=ASSET,
        model_name=AESTHETIC_MODEL,
        model_version=VERSION,
        overall_score=0.7,
        scene=ScenePrediction(label="landscape", class_index=5, confidence=0.9),
        attributes=[
            AttributePrediction(name=f"attribute{i}", score=0.1) for i in range(11)
        ],
        inference_time_ms=12,
        predicted_at=NOW,
    )


def metadata():
    return VisualMetadataSummary(
        prediction_id=1,
        asset_id=ASSET,
        filename="photo.jpg",
        provider="smolvlm",
        model_name="SmolVLM",
        model_revision="d" * 40,
        prompt_version="smolvlm-metadata-v2",
        schema_version="1.1",
        caption="A forest.",
        caption_budget_status="below_limit",
        generated_scene_label="landscape",
        scene_format_status="accepted",
        generated_objects=("tree",),
        objects_format_status="accepted",
        review_status="unreviewed",
        created_at=NOW,
    )


def recommend_response(request):
    return RecommendationResponse(
        query=request.retrieval.query,
        target_scene=request.target_scene,
        requested_weights=request.weights,
        aesthetic_model_name=request.aesthetic_model_name,
        aesthetic_model_version=request.aesthetic_model_version,
        missing_prediction_policy="retrieval_only",
        candidate_count=1,
        candidates_with_predictions=1,
        candidates_without_predictions=0,
        count=1,
        results=[
            RecommendationResult(
                asset_id=ASSET,
                filename="photo.jpg",
                rank=1,
                retrieval_rank=1,
                retrieval_fusion_score=0.01,
                aesthetic_prediction_available=True,
                overall_aesthetic_score=0.7,
                scene_label="landscape",
                scene_confidence=0.9,
                aesthetic_model_name=AESTHETIC_MODEL,
                aesthetic_model_version=VERSION,
                components=RecommendationComponents(retrieval=0.9, aesthetic=0.7),
                effective_weights=RecommendationWeights(),
                contributions=RecommendationContributions(retrieval=0.5, aesthetic=0.2),
                recommendation_score=0.7,
            )
        ],
    )


class PublicAssetWithPath(AssetSummary):
    file_path: str


class LiveToolTests(unittest.TestCase):
    def setUp(self):
        self.catalog = Mock()
        self.catalog.asset_details.return_value = asset()
        self.catalog.aesthetic_result.return_value = prediction()
        self.catalog.visual_metadata.return_value = [metadata()]
        self.semantic = Mock(
            side_effect=lambda request: TextSearchResponse(
                query=request.query,
                model_name=CLIP_MODEL,
                count=1,
                results=[
                    SearchResult(
                        asset_id=OTHER,
                        filename="other.jpg",
                        model_name=CLIP_MODEL,
                        score=0.85,
                    )
                ],
                encoding_latency_ms=1,
                retrieval_latency_ms=1,
                total_latency_ms=2,
            )
        )
        self.visual = Mock(
            return_value=SearchResponse(
                query_asset_id=ASSET,
                count=1,
                results=[
                    SearchResult(
                        asset_id=OTHER,
                        filename="other.jpg",
                        model_name=DINO_MODEL,
                        score=0.91,
                    )
                ],
            )
        )
        self.recommend = Mock(side_effect=recommend_response)
        self.registry = build_tool_registry(
            catalog=self.catalog,
            semantic_search=self.semantic,
            visual_search=self.visual,
            recommend=self.recommend,
            aesthetic_model_version=VERSION,
        )

    def call(self, name, **args):
        return self.registry.execute(ToolCall(name=name, arguments=args)).data

    def test_six_bindings_no_resources_invoked_at_construction(self):
        self.assertEqual(
            set(self.registry.available_names),
            set(TOOL_CATALOG) - {"catalog_query"},
        )
        self.assertEqual(self.catalog.mock_calls, [])
        self.semantic.assert_not_called()
        self.visual.assert_not_called()
        self.recommend.assert_not_called()

    def test_semantic_query_is_bounded_and_unchanged(self):
        result = self.call("image_search", query="mountains", top_k=3)
        request = self.semantic.call_args.args[0]
        self.assertEqual((request.query, request.top_k), ("mountains", 3))
        self.assertEqual(result["source"], "clip_semantic_retrieval")
        self.assertEqual(result["results"][0]["asset_id"], OTHER)

    def test_invalid_args_stop_before_services(self):
        with self.assertRaises(ToolArgumentsError):
            self.call("image_search", query="mountains", top_k=50)
        self.semantic.assert_not_called()

    def test_visual_reuses_index_and_excludes_self(self):
        evidence = self.call("visual_similarity", asset_id=ASSET, top_k=2)
        request = self.visual.call_args.args[0]
        self.assertTrue(request.exclude_self)
        self.assertEqual(request.model_name, DINO_MODEL)
        self.assertEqual(evidence["results"][0]["asset_id"], OTHER)

    def test_search_rejects_self_match_and_model_mismatch(self):
        response = self.visual.return_value
        for changes in ({"asset_id": ASSET}, {"model_name": CLIP_MODEL}):
            with self.subTest(changes=changes):
                self.visual.return_value = response.model_copy(
                    update={"results": [response.results[0].model_copy(update=changes)]}
                )
                with self.assertRaises(ToolExecutionError):
                    self.call("visual_similarity", asset_id=ASSET)

    def test_duplicate_search_results_rejected(self):
        response = self.visual.return_value
        self.visual.return_value = response.model_copy(
            update={"count": 2, "results": response.results * 2}
        )
        with self.assertRaises(ToolExecutionError):
            self.call("visual_similarity", asset_id=ASSET)

    def test_public_catalog_excludes_path(self):
        self.catalog.asset_details.return_value = PublicAssetWithPath(
            **asset().model_dump(), file_path="C:/private/photo.jpg"
        )
        result = self.call("asset_details", asset_id=ASSET)
        self.assertEqual(result["asset"]["width"], 100)
        self.assertNotIn("file_path", json.dumps(result))
        self.assertNotIn("private", json.dumps(result))

    def test_asset_filename_must_be_basename(self):
        self.catalog.asset_details.return_value = asset().model_copy(
            update={"filename": "private/photo.jpg"}
        )
        with self.assertRaises(ToolExecutionError):
            self.call("asset_details", asset_id=ASSET)

    def test_stored_aesthetic_model_version(self):
        result = self.call("aesthetic_results", asset_id=ASSET)
        self.catalog.aesthetic_result.assert_called_once_with(ASSET, VERSION)
        self.assertEqual(result["evidence_kind"], "model_prediction")
        self.assertEqual(result["prediction"]["overall_score"], 0.7)
        self.assertEqual(len(result["prediction"]["attributes"]), 11)

    def test_aesthetic_version_mismatch_is_rejected(self):
        self.catalog.aesthetic_result.return_value = prediction().model_copy(
            update={"model_version": "other"}
        )
        with self.assertRaises(ToolExecutionError):
            self.call("aesthetic_results", asset_id=ASSET)

    def test_missing_catalog_and_missing_prediction_are_distinct(self):
        self.catalog.aesthetic_result.return_value = None
        self.assertEqual(
            self.call("aesthetic_results", asset_id=ASSET)["status"], "no_evidence"
        )
        self.catalog.asset_details.return_value = None
        for tool in ("asset_details", "aesthetic_results", "visual_metadata"):
            with self.subTest(tool=tool):
                self.assertEqual(self.call(tool, asset_id=ASSET)["status"], "not_found")
        self.catalog.visual_metadata.assert_not_called()

    def test_missing_vector_returns_not_found(self):
        self.visual.side_effect = AssetNotFoundError(ASSET)
        self.assertEqual(
            self.call("visual_similarity", asset_id=ASSET)["status"], "not_found"
        )

    def test_vlm_provenance_and_caption_bound(self):
        self.catalog.visual_metadata.return_value = [
            metadata().model_copy(update={"caption": "x" * 700})
        ]
        data = self.call("visual_metadata", asset_id=ASSET, limit=1)
        self.catalog.visual_metadata.assert_called_once_with(ASSET, 1)
        row = data["results"][0]
        self.assertEqual(row["evidence_kind"], "generated_observation")
        self.assertEqual(row["review_status"], "unreviewed")
        self.assertEqual(len(row["caption"]), 512)
        self.assertTrue(row["caption_projection_truncated"])
        self.assertNotIn("raw_evidence", row)

    def test_vlm_rejected_or_wrong_asset_never_exposed(self):
        for changes in ({"review_status": "rejected"}, {"asset_id": OTHER}):
            with self.subTest(changes=changes):
                self.catalog.visual_metadata.return_value = [
                    metadata().model_copy(update=changes)
                ]
                with self.assertRaises(ToolExecutionError):
                    self.call("visual_metadata", asset_id=ASSET)

    def test_vlm_no_evidence_is_explicit(self):
        self.catalog.visual_metadata.return_value = []
        result = self.call("visual_metadata", asset_id=ASSET)
        self.assertEqual(result["status"], "no_evidence")
        self.assertEqual(result["results"], [])

    def test_recommendation_fixed_pool_and_trusted_version(self):
        result = self.call(
            "recommend_images",
            query="beautiful forests",
            target_scene="landscape",
            top_k=3,
        )
        request = self.recommend.call_args.args[0]
        self.assertEqual(request.retrieval.candidate_k, 30)
        self.assertEqual(request.retrieval.top_k, 30)
        self.assertEqual(request.retrieval.visual_weight, 0)
        self.assertIsNone(request.retrieval.filters)
        self.assertEqual(request.aesthetic_model_version, VERSION)
        self.assertIsNone(request.preference_profile_id)
        self.assertEqual(request.weights.preference, 0)
        self.assertEqual(result["results"][0]["rank"], 1)
        self.assertEqual(result["target_scene"], "landscape")

    def test_recommendation_version_cannot_be_supplied_by_model(self):
        with self.assertRaises(ToolArgumentsError):
            self.call("recommend_images", query="mountains", model_version="fake")
        self.recommend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
