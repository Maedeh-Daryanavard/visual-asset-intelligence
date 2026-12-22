"""Model-free lifecycle, configuration and identity validation."""

import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES
from visual_asset_intelligence.services import iaqa_runtime as runtime
from visual_asset_intelligence.services.iaqa_service import IAQAService

SHA = "b" * 64
VERSIONS = {"teacher": "sha256-" + "a" * 64, "student": "sha256-" + SHA}


def settings_for(root):
    paths = {}
    for key in ("iaqa_checkpoint", "iaqa_student_checkpoint", "scene_checkpoint"):
        path = root / key
        path.write_bytes(b"synthetic")
        paths[key] = path
    return SimpleNamespace(
        **paths,
        iaqa_enabled=True,
        iaqa_student_enabled=True,
        iaqa_default_model="teacher",
        iaqa_device="cpu",
        iaqa_threads=4,
        iaqa_student_sha256=SHA,
    )


class FakeService:
    def __init__(self, model):
        self.predictor = SimpleNamespace(
            model_name=runtime.MODEL_NAMES[model], model_version=VERSIONS[model]
        )

    def predict_image(self, path):
        return SimpleNamespace(
            **vars(self.predictor),
            attributes=[SimpleNamespace(name=name) for name in ATTRIBUTES],
        )


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.settings = settings_for(Path(directory.name))
        self.loads = []

        def build(settings, model):
            self.loads.append(model)
            return FakeService(model)

        self.slot = runtime.ModelSlot(build)
        for key, value in (
            ("get_settings", lambda: self.settings),
            ("_slot", self.slot),
        ):
            patcher = patch.object(runtime, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_discovery_is_lazy_and_distinguishes_models(self):
        teacher = runtime.serving_info()
        student = runtime.serving_info("student")
        self.assertEqual(teacher["model_name"], "scene-aware-vit")
        self.assertEqual(student["model_name"], "scene-aware-hybrid-snn")
        self.assertTrue(student["configured"])
        self.assertFalse(teacher["model_loaded"])
        self.assertEqual(student["max_resident_models"], 1)
        self.assertEqual(self.loads, [])
        catalog = runtime.serving_catalog()
        self.assertEqual(len(catalog["models"]), 2)
        self.assertEqual(catalog["default_model"], "teacher")

    def test_reuse_switch_and_restore(self):
        with runtime.acquire_iaqa_service() as service:
            ref = weakref.ref(service)
        del service
        self.assertEqual(
            runtime.predict_aesthetics("image").model_version, VERSIONS["teacher"]
        )
        self.assertEqual(self.loads, ["teacher"])
        self.assertIsNotNone(ref())
        result = runtime.predict_aesthetics("image", "student")
        self.assertIsNone(ref())
        self.assertEqual(result.model_version, VERSIONS["student"])
        self.assertFalse(runtime.serving_info("teacher")["model_loaded"])
        self.assertTrue(runtime.serving_info("student")["model_loaded"])
        runtime.predict_aesthetics("image", "teacher")
        self.assertEqual(self.loads, ["teacher", "student", "teacher"])

    def test_disabled_missing_and_unpinned_student_never_fallback(self):
        cases = (
            ("iaqa_student_enabled", False, "disabled"),
            ("iaqa_student_sha256", None, "invalid_configuration"),
            ("iaqa_student_sha256", "XYZ", "invalid_configuration"),
            ("iaqa_student_checkpoint", Path("missing.pt"), "missing_checkpoint"),
            ("iaqa_enabled", False, "disabled"),
        )
        for field, value, status in cases:
            with self.subTest(field=field):
                with patch.object(self.settings, field, value):
                    self.assertEqual(runtime.serving_info("student")["status"], status)
                    with self.assertRaises(runtime.IAQAUnavailableError):
                        runtime.predict_aesthetics("image", "student")
        self.assertEqual(self.loads, [])

    def test_configured_default_does_not_change_visual_lime_model(self):
        self.settings.iaqa_default_model = "student"
        self.assertEqual(
            runtime.predict_aesthetics("image").model_version, VERSIONS["student"]
        )
        with runtime.exclusive_iaqa_predictor() as predictor:
            self.assertEqual(predictor.model_version, VERSIONS["teacher"])
            with self.assertRaises(runtime.IAQABusyError):
                runtime.predict_aesthetics("image")
        self.assertEqual(self.loads, ["student", "teacher"])

    def test_lock_released_after_exception(self):
        with self.assertRaisesRegex(ValueError, "synthetic"):
            with runtime.acquire_iaqa_service("teacher"):
                with self.assertRaises(runtime.IAQABusyError):
                    runtime.predict_aesthetics("image", "student")
                raise ValueError("synthetic")
        runtime.predict_aesthetics("image", "student")
        self.assertEqual(self.loads, ["teacher", "student"])

    def test_failure_does_not_fallback_and_next_request_can_recover(self):
        runtime.predict_aesthetics("image", "teacher")
        with patch.object(self.slot, "_builder", side_effect=ValueError("bad weights")):
            with self.assertRaises(runtime.IAQAUnavailableError):
                runtime.predict_aesthetics("image", "student")
        self.assertIsNone(self.slot.snapshot())
        self.assertEqual(self.loads, ["teacher"])
        runtime.predict_aesthetics("image", "student")
        self.assertEqual(self.loads, ["teacher", "student"])

    def test_wrong_returned_identity_rejected(self):
        with runtime.acquire_iaqa_service("teacher") as service:
            with patch.object(
                service,
                "predict_image",
                return_value=FakeService("student").predict_image("image"),
            ):
                with self.assertRaises(runtime.IAQAUnavailableError):
                    runtime.checked_prediction(service, "image")

    def test_shared_service_preserves_native_student_output(self):
        image = self.settings.scene_checkpoint.parent / "image.png"
        Image.new("RGB", (20, 20)).save(image)
        classifier = Mock()
        classifier.predict.return_value = {
            "label": "landscape",
            "class_index": 5,
            "confidence": 0.9,
        }
        predictor = Mock()
        predictor.model_name = runtime.MODEL_NAMES["student"]
        predictor.model_version = VERSIONS["student"]
        predictor.predict.return_value = {
            "model_name": predictor.model_name,
            "model_version": predictor.model_version,
            "overall_score": 0.62,
            "attributes": {name: 0.1 for name in ATTRIBUTES},
        }
        service = IAQAService(classifier, predictor)
        result = runtime.checked_prediction(service, image)
        self.assertEqual(result.model_version, VERSIONS["student"])
        self.assertEqual(result.overall_score, 0.62)
        self.assertEqual(result.scene.class_index, 5)
        self.assertEqual(len(result.attributes), 11)
        self.assertEqual(predictor.predict.call_args.kwargs["scene_index"], 5)

    def test_changed_pin_never_reuses_previous_student(self):
        runtime.predict_aesthetics("image", "student")
        self.settings.iaqa_student_sha256 = "c" * 64
        with self.assertRaises(runtime.IAQAUnavailableError):
            runtime.predict_aesthetics("image", "student")
        self.assertIsNone(self.slot.snapshot())


if __name__ == "__main__":
    unittest.main()
