"""Offline regression and evidence-bound structured metadata tests."""

import hashlib
import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image
from pydantic import ValidationError

from visual_asset_intelligence.datasets.aadb import SCENE_LABELS
from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.errors import GenerationConfigError
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.generation.providers import (
    ProviderRegistry,
    VisionProvider,
)
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.generation.smolvlm import (
    MODEL_ID,
    MODEL_REVISION,
    PROVIDER_NAME,
)
from visual_asset_intelligence.generation.visual_metadata import (
    PROMPTS,
    extract_metadata,
    parse_objects,
    parse_scene,
    select_scene_samples,
)
from visual_asset_intelligence.schemas.generation import ProviderOutput
from visual_asset_intelligence.schemas.visual_metadata import VisualMetadata


def make_image():
    buffer = BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, format="PNG")
    return ImageInput(buffer.getvalue())


class FakeVision(VisionProvider):
    def __init__(self):
        self.prompts = []

    def generate(self, request, image, *, timeout_seconds):
        self.prompts.append(request.prompt)
        return ProviderOutput(
            text={
                PROMPTS["caption"]: "A tree beside a bench.",
                PROMPTS["scene"]: "plant",
                PROMPTS["objects"]: "tree, bench",
            }[request.prompt]
        )


class VisualMetadataTests(unittest.TestCase):
    def test_exact_scene_labels(self):
        for label in SCENE_LABELS:
            with self.subTest(label=label):
                self.assertEqual(parse_scene(label.upper() + "."), (label, "accepted"))
        self.assertEqual(parse_scene("Scene: landscape"), ("landscape", "accepted"))
        self.assertEqual(parse_scene("unknown"), (None, "unknown"))
        self.assertEqual(parse_scene("A forest landscape"), (None, "unparsed"))
        self.assertEqual(parse_scene("landscape or plant"), (None, "unparsed"))

    def test_objects(self):
        self.assertEqual(
            parse_objects("Objects: Tree, chair, and tree."),
            (("tree", "chair"), "accepted"),
        )
        self.assertEqual(parse_objects("unknown"), ((), "unknown"))
        for raw in [
            "one,two,three,four,five,six",
            "There are many objects in the image",
            "tree,,bench",
            "tree, unknown",
            '["tree", "bench"]',
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(parse_objects(raw), ((), "unparsed"))

    def test_balanced_reproducibility(self):
        samples = []
        for scene in SCENE_LABELS:
            for i in range(3):
                samples.append(
                    {
                        "asset_id": f"{scene}-{i}",
                        "reference_scene_label": scene,
                        "scene_label_source": "cadb_match",
                    }
                )
            samples.append(
                {
                    "asset_id": f"{scene}-unverified",
                    "reference_scene_label": scene,
                    "scene_label_source": "classifier",
                }
            )
        manifest = {"samples": samples}
        first = select_scene_samples(manifest, 2, 42)
        second = select_scene_samples({"samples": list(reversed(samples))}, 2, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertTrue(all(x["scene_label_source"] == "cadb_match" for x in first))
        with self.assertRaises(ValueError):
            select_scene_samples(manifest, 4, 42)

    def test_default_registry_remains_lazy(self):
        with patch(
            "visual_asset_intelligence.generation.registry.resolve_snapshot"
        ) as resolve:
            service = GenerationService(
                GenerationSettings(
                    vision=ModelConfig(provider=PROVIDER_NAME, model=MODEL_ID)
                )
            )
            self.assertEqual(service.configuration().vision.status, "registered")
            self.assertEqual(service.configuration().vision.kind, "local")
            resolve.assert_not_called()
            service.close()

    def create_metadata(self):
        adapter = FakeVision()
        registry = ProviderRegistry()
        registry.register_vision(PROVIDER_NAME, "local", lambda _: adapter)
        service = GenerationService(
            GenerationSettings(
                vision=ModelConfig(provider=PROVIDER_NAME, model=MODEL_ID)
            ),
            registry,
        )
        image = make_image()
        try:
            result = extract_metadata(service, image)
        finally:
            service.close()
        self.assertEqual(adapter.prompts, list(PROMPTS.values()))
        self.assertEqual(result.asset_id, hashlib.sha256(image.data).hexdigest())
        self.assertEqual(result.model_revision, MODEL_REVISION)
        return result

    def test_extract_fields_and_raw_evidence(self):
        result = self.create_metadata()
        self.assertEqual(result.caption, "A tree beside a bench.")
        self.assertEqual(result.scene_label, "plant")
        self.assertEqual(result.objects, ("tree", "bench"))
        self.assertEqual(result.scene_response.text, "plant")
        self.assertEqual(result.objects_response.text, "tree, bench")
        self.assertEqual(
            VisualMetadata.model_validate_json(result.model_dump_json()), result
        )

    def test_inconsistent_metadata_rejected(self):
        result = self.create_metadata()
        for changes in [
            {"caption": "Not generated"},
            {"scene_label": None},
            {"scene_label": "animal"},
            {"objects": ["unrelated"]},
            {"scene_status": "unparsed"},
            {"objects_status": "unknown"},
            {"objects": ["tree", "TREE"]},
        ]:
            with self.subTest(changes=changes):
                with self.assertRaises(ValidationError):
                    VisualMetadata.model_validate(result.model_dump() | changes)

    def test_mock_rejected(self):
        service = GenerationService(
            GenerationSettings.from_env({"VAI_VLM_PROVIDER": "mock"})
        )
        with self.assertRaises(GenerationConfigError):
            extract_metadata(service, make_image())
