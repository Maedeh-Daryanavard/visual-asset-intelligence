"""Contract tests for the dashboard's five search modes."""

import json
import unittest
from io import BytesIO

from PIL import Image

from frontend.search_payloads import (
    MODES,
    build_search_spec,
    prepare_image,
    query_signature,
)


class SearchPayloadTests(unittest.TestCase):
    def setUp(self):
        self.asset = "a" * 64

    def test_uploaded_visual(self):
        spec = build_search_spec(MODES[0], top_k=7, threshold=0.25)
        self.assertEqual(spec.path, "/retrieval/search-by-image")
        self.assertTrue(spec.upload)
        self.assertEqual(spec.payload, {"top_k": 7, "score_threshold": 0.25})

    def test_indexed_visual(self):
        spec = build_search_spec(MODES[1], asset_id=self.asset)
        self.assertEqual(spec.path, "/retrieval/search")
        self.assertFalse(spec.upload)
        self.assertEqual(spec.payload["asset_id"], self.asset)
        self.assertTrue(spec.payload["exclude_self"])

    def test_semantic(self):
        spec = build_search_spec(MODES[2], query=" sunset ")
        self.assertEqual(spec.path, "/retrieval/search-by-text")
        self.assertEqual(spec.payload["query"], "sunset")
        self.assertNotIn("score_threshold", spec.payload)

    def test_indexed_hybrid(self):
        spec = build_search_spec(
            MODES[3],
            asset_id=self.asset,
            query="sunset",
            visual_weight=0.25,
            filters={"orientation": "landscape"},
        )
        self.assertEqual(spec.path, "/retrieval/search-hybrid")
        self.assertEqual(spec.payload["semantic_weight"], 0.75)
        self.assertEqual(spec.payload["filters"], {"orientation": "landscape"})

    def test_uploaded_hybrid(self):
        spec = build_search_spec(
            MODES[4], query="sunset", filters={"image_format": "JPEG"}
        )
        self.assertEqual(spec.path, "/retrieval/search-hybrid-by-image")
        self.assertTrue(spec.upload)
        self.assertEqual(json.loads(spec.payload["filters"]), {"image_format": "JPEG"})

    def test_invalid_asset(self):
        with self.assertRaises(ValueError):
            build_search_spec(MODES[1], asset_id="not_an_id")

    def test_blank_query(self):
        for mode in MODES[2:]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                build_search_spec(mode, asset_id=self.asset, query=" ")

    def test_invalid_pool(self):
        with self.assertRaises(ValueError):
            build_search_spec(MODES[4], query="lake", candidate_k=3, top_k=5)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            build_search_spec(MODES[0], threshold=1.1)

    def test_invalid_weights(self):
        with self.assertRaises(ValueError):
            build_search_spec(MODES[4], query="lake", visual_weight=1.5)

    def test_invalid_filters(self):
        with self.assertRaises(ValueError):
            build_search_spec(MODES[4], query="lake", filters={"orientation": "wrong"})

    def test_signature_changes(self):
        spec = build_search_spec(MODES[0])
        modified = build_search_spec(MODES[0], top_k=10)
        self.assertEqual(query_signature(spec, b"a"), query_signature(spec, b"a"))
        self.assertNotEqual(query_signature(spec, b"a"), query_signature(spec, b"b"))
        self.assertNotEqual(
            query_signature(spec, b"a"), query_signature(modified, b"a")
        )

    def test_preview(self):
        content = BytesIO()
        Image.new("RGB", (800, 400), "white").save(content, format="PNG")
        preview = prepare_image("test.png", content.getvalue())
        self.assertEqual(preview.size, (600, 300))
        self.assertEqual(preview.mode, "RGB")

    def test_corrupted_image(self):
        with self.assertRaises(ValueError):
            prepare_image("test.jpg", b"invalid image")

    def test_invalid_extension(self):
        with self.assertRaises(ValueError):
            prepare_image("test.svg", b"<svg/>")
