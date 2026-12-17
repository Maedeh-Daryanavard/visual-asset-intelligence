"""Regression tests for the two pinned models and stricter object parsing."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.errors import GenerationConfigError
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.generation.smolvlm import (
    MODEL_500_ID,
    MODEL_500_REVISION,
    MODEL_ID,
    MODEL_REVISION,
    PROVIDER_NAME,
    get_model_revision,
    resolve_snapshot,
)
from visual_asset_intelligence.schemas.visual_metadata import (
    parse_objects,
    parse_objects_v1,
)


class QualityControlTests(unittest.TestCase):
    def test_sentences_are_not_object_lists(self):
        for text in [
            "the street is busy",
            "the sun is shining brightly",
            "people are standing",
            "tree, the building is tall",
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse_objects(text), ((), "unparsed"))

    def test_valid_phrases_and_unknown(self):
        self.assertEqual(
            parse_objects("Tree, the building, traffic lights."),
            (("tree", "the building", "traffic lights"), "accepted"),
        )
        self.assertEqual(parse_objects("unknown"), ((), "unknown"))

    def test_legacy_parser_remains_available(self):
        self.assertEqual(
            parse_objects_v1("the street is busy"),
            (("the street is busy",), "accepted"),
        )

    def test_model_revisions_are_explicit(self):
        self.assertEqual(get_model_revision(MODEL_ID), MODEL_REVISION)
        self.assertEqual(get_model_revision(MODEL_500_ID), MODEL_500_REVISION)
        with self.assertRaises(GenerationConfigError):
            get_model_revision("untrusted-model")

    def test_500m_download_is_pinned_and_selective(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / MODEL_500_REVISION
            path.mkdir()
            (path / "model.safetensors").touch()
            hub = MagicMock()
            hub.snapshot_download.return_value = str(path)
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                self.assertEqual(resolve_snapshot(model_id=MODEL_500_ID), path)
                args = hub.snapshot_download.call_args.kwargs
                self.assertEqual(args["repo_id"], MODEL_500_ID)
                self.assertEqual(args["revision"], MODEL_500_REVISION)
                self.assertTrue(args["local_files_only"])
                self.assertNotIn("onnx/*", args["allow_patterns"])

    def test_default_registry_reports_500m_without_loading(self):
        with patch(
            "visual_asset_intelligence.generation.registry.resolve_snapshot"
        ) as resolve:
            service = GenerationService(
                GenerationSettings(
                    vision=ModelConfig(provider=PROVIDER_NAME, model=MODEL_500_ID)
                )
            )
            self.assertEqual(service.configuration().vision.status, "registered")
            resolve.assert_not_called()
            service.close()
