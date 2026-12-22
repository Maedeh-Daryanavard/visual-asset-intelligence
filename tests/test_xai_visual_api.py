"""Read-only visual HTTP contract with real local LIME and synthetic predictions."""

import base64
import hashlib
import importlib.util
import os
import tempfile
import unittest
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from visual_asset_intelligence.api import xai
from visual_asset_intelligence.schemas.visual_xai import VisualLimeConfig
from visual_asset_intelligence.xai import visual_runtime as runtime

VERSION = "sha256-" + "a" * 64
NUMPY_INSTALLED = importlib.util.find_spec("numpy") is not None


class FakePredictor:
    model_name = "scene-aware-vit"
    model_version = VERSION

    def __init__(self):
        self.calls = []
        self.offset = 0.0

    def predict(self, image, scene_index):
        self.calls.append(scene_index)
        score = sum(image.resize((1, 1)).getpixel((0, 0))) / (255 * 3)
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "scene_index": scene_index,
            "overall_score": score + self.offset,
            "attributes": {name: score for name in runtime.ATTRIBUTES},
        }


class VisualConfigTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(xai.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_disabled_default_keeps_numeric_routes(self):
        with patch.dict(os.environ, {"VAI_XAI_VISUAL_ENABLED": "0"}):
            config = self.client.get("/xai/config").json()
            self.assertTrue(config["ranking_available"])
            self.assertFalse(config["visual_lime_available"])
            self.assertEqual(config["visual_lime"]["status"], "disabled")
            response = self.client.post("/xai/visual/lime", json={"asset_id": "0" * 64})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_enabled_missing_dependencies(self):
        with patch.dict(os.environ, {"VAI_XAI_VISUAL_ENABLED": "1"}):
            with patch.object(runtime.importlib.util, "find_spec", return_value=None):
                self.assertEqual(runtime.visual_configuration().status, "unavailable")

    def test_reject_invalid_parameters_without_model(self):
        invalid = [
            {"asset_id": "invalid"},
            {"asset_id": "a" * 64, "path": "private.jpg"},
            {"asset_id": "a" * 64, "scene_label": "night"},
            {"asset_id": "a" * 64, "samples": 257},
            {"asset_id": "a" * 64, "samples": "128"},
            {"asset_id": "a" * 64, "regions": True},
            {"asset_id": "a" * 64, "seed": -1},
            {"asset_id": "a" * 64, "model_version": "arbitrary"},
        ]
        with patch.object(xai, "explain_visual") as explain:
            for payload in invalid:
                with self.subTest(payload=payload):
                    response = self.client.post("/xai/visual/lime", json=payload)
                    self.assertEqual(response.status_code, 422, response.text)
                    self.assertNotIn("private.jpg", response.text)
            explain.assert_not_called()

    def test_busy_slot_released_on_error(self):
        self.assertTrue(xai._VISUAL_SLOT.acquire(blocking=False))
        try:
            response = self.client.post("/xai/visual/lime", json={"asset_id": "a" * 64})
            self.assertEqual(response.status_code, 429)
        finally:
            xai._VISUAL_SLOT.release()
        with patch.object(
            xai, "explain_visual", side_effect=RuntimeError("private path")
        ):
            response = self.client.post("/xai/visual/lime", json={"asset_id": "a" * 64})
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("private path", response.text)
        self.assertTrue(xai._VISUAL_SLOT.acquire(blocking=False))
        xai._VISUAL_SLOT.release()


@unittest.skipUnless(NUMPY_INSTALLED, "Install the optional XAI extra")
class VisualEvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "image.png"
        image = Image.new("RGB", (48, 48), (255, 255, 255))
        image.save(self.path)
        self.asset = runtime.AssetSource(
            hashlib.sha256(self.path.read_bytes()).hexdigest(),
            self.path.name,
            self.path,
        )
        self.predictor = FakePredictor()
        self.stored = runtime.StoredPrediction(
            7,
            self.predictor.model_name,
            VERSION,
            "landscape",
            5,
            {name: 1.0 for name in runtime.TARGETS},
        )
        app = FastAPI()
        app.include_router(xai.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        @contextmanager
        def acquire():
            yield self.predictor

        for name, value in (
            ("ALLOWED_ROOT", self.root),
            (
                "visual_configuration",
                lambda: VisualLimeConfig(
                    enabled=True, available=True, status="configured"
                ),
            ),
            ("read_asset", lambda asset_id: self.asset),
            ("read_prediction", lambda *args: self.stored),
            ("acquire_predictor", acquire),
        ):
            manager = patch.object(runtime, name, value)
            manager.start()
            self.addCleanup(manager.stop)

    def request(self, **overrides):
        return self.client.post(
            "/xai/visual/lime",
            json={
                "asset_id": self.asset.asset_id,
                "model_version": VERSION,
                "segmentation": "grid",
                "regions": 9,
                "samples": 64,
                "baseline": "gray",
                **overrides,
            },
        )

    def test_one_fit_all_outputs_and_valid_pngs(self):
        response = self.request()
        self.assertEqual(response.status_code, 200, response.text[:1000])
        result = response.json()
        self.assertEqual(result["asset_id"], self.asset.asset_id)
        self.assertEqual(result["prediction_id"], 7)
        self.assertEqual(result["scene_label"], "landscape")
        self.assertEqual(result["model_calls"], 64)
        self.assertEqual(self.predictor.calls, [5] * 64)
        self.assertEqual(result["fit_count"] + result["heldout_count"], 64)
        self.assertEqual(set(result["targets"]), set(runtime.TARGETS))
        self.assertEqual(result["evidence_origin"], "stored_catalog_prediction")
        images = [result["original_png_base64"], result["boundaries_png_base64"]]
        for target in result["targets"].values():
            self.assertEqual(target["parity"]["absolute_error"], 0)
            self.assertEqual(len(target["coefficients"]), result["actual_regions"])
            images.append(target["overlay_png_base64"])
        for encoded in images:
            with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.size, (48, 48))
                image.verify()

    def test_original_parity_failure_stops_after_first_prediction(self):
        self.predictor.offset = 0.01
        response = self.request()
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.predictor.calls, [5])

    def test_checkpoint_mismatch_and_infeasible_masks_no_inference(self):
        response = self.request(model_version="sha256-" + "b" * 64)
        self.assertEqual(response.status_code, 409)
        response = self.request(regions=48)
        self.assertEqual(response.status_code, 422)
        self.assertFalse(self.predictor.calls)

    def test_content_mismatch_and_outside_root_no_inference(self):
        self.path.write_bytes(b"changed")
        self.assertEqual(self.request().status_code, 409)
        with patch.object(runtime, "ALLOWED_ROOT", self.root / "other"):
            self.assertEqual(self.request().status_code, 403)
        self.assertFalse(self.predictor.calls)

    def test_missing_and_oversized_images(self):
        with patch.object(runtime, "MAX_SOURCE_BYTES", 4):
            self.assertEqual(self.request().status_code, 413)
        with patch.object(runtime, "MAX_SOURCE_PIXELS", 500):
            self.assertEqual(self.request().status_code, 413)
        self.path.unlink()
        self.assertEqual(self.request().status_code, 404)
        self.assertFalse(self.predictor.calls)

    def test_incomplete_stored_prediction_and_missing_prediction(self):
        del self.stored.scores["Symmetry"]
        self.assertEqual(self.request().status_code, 409)
        with patch.object(
            runtime,
            "read_prediction",
            side_effect=runtime.VisualXaiError(
                404, "Matching stored IAQA prediction not found."
            ),
        ):
            self.assertEqual(self.request().status_code, 404)
        self.assertFalse(self.predictor.calls)


@unittest.skipUnless(
    importlib.util.find_spec("sqlalchemy")
    and importlib.util.find_spec("pydantic_settings"),
    "Database/runtime extra not installed",
)
class SharedInferenceLockTests(unittest.TestCase):
    def test_explanation_reuses_model_and_releases_lock_on_failure(self):
        from types import SimpleNamespace

        from visual_asset_intelligence.services import iaqa_runtime

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            checkpoint.write_bytes(b"synthetic")
            settings = SimpleNamespace(
                iaqa_enabled=True,
                iaqa_student_enabled=False,
                iaqa_default_model="teacher",
                iaqa_device="cpu",
                iaqa_threads=4,
                iaqa_checkpoint=checkpoint,
                scene_checkpoint=checkpoint,
                iaqa_student_checkpoint=checkpoint,
                iaqa_student_sha256=None,
            )
            predictor = FakePredictor()
            service = SimpleNamespace(predictor=predictor)
            slot = iaqa_runtime.ModelSlot(lambda settings, model: service)
            with (
                patch.object(iaqa_runtime, "_slot", slot),
                patch.object(iaqa_runtime, "get_settings", return_value=settings),
            ):
                with self.assertRaises(ValueError):
                    with iaqa_runtime.exclusive_iaqa_predictor() as selected:
                        self.assertIs(selected, predictor)
                        with self.assertRaises(iaqa_runtime.IAQABusyError):
                            with iaqa_runtime.exclusive_iaqa_predictor():
                                self.fail("Concurrent model acquisition succeeded")
                        raise ValueError("synthetic failure")
                with iaqa_runtime.exclusive_iaqa_predictor() as selected:
                    self.assertIs(selected, predictor)
