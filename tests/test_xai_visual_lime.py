"""Model-free LIME correctness and optional SLIC smoke tests."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("Visual LIME requires NumPy.")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from test_xai_attribution import make_response  # noqa: E402

from scripts.explain_visual_lime import (  # noqa: E402
    TARGETS,
    make_fixed_scene_predictor,
    read_target,
    save_outputs,
)
from visual_asset_intelligence.datasets.aadb import (
    ATTRIBUTES,  # noqa: E402
    sha256_file,  # noqa: E402
)
from visual_asset_intelligence.xai.ranking import audit_response  # noqa: E402
from visual_asset_intelligence.xai.visual_lime import (  # noqa: E402
    explain_image,
    local_weights,
    perturb,
    region_baseline,
    render_boundaries,
    render_overlay,
    sample_masks,
    segment_image,
)


def sample_image():
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)


class LimeTests(unittest.TestCase):
    def test_segmentation_and_perturbation(self):
        rgb = sample_image()
        before = rgb.copy()
        labels = segment_image(rgb, requested=16, method="grid")
        n = len(np.unique(labels))
        self.assertEqual(labels.shape, rgb.shape[:2])
        np.testing.assert_array_equal(np.unique(labels), np.arange(n))
        baseline = region_baseline(rgb, labels, "region_mean")
        self.assertEqual(baseline.dtype, np.uint8)
        np.testing.assert_array_equal(perturb(rgb, labels, baseline, np.ones(n)), rgb)
        np.testing.assert_array_equal(
            perturb(rgb, labels, baseline, np.zeros(n)), baseline
        )
        mask = np.ones(n)
        mask[0] = 0
        changed = perturb(rgb, labels, baseline, mask)
        np.testing.assert_array_equal(changed[labels != 0], rgb[labels != 0])
        np.testing.assert_array_equal(changed[labels == 0], baseline[labels == 0])
        np.testing.assert_array_equal(rgb, before)

    @unittest.skipUnless(
        importlib.util.find_spec("skimage"), "SLIC extra not installed"
    )
    def test_slic_nonempty_and_reproducible(self):
        # Smooth color regions avoid a pathological noise-only SLIC example.
        y, x = np.indices((96, 128))
        rgb = np.stack((x, y, (x + y) // 2), axis=-1).astype(np.uint8)
        first = segment_image(rgb, requested=24, method="slic")
        second = segment_image(rgb, requested=24, method="slic")
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, rgb.shape[:2])
        self.assertGreaterEqual(len(np.unique(first)), 2)

    def test_mask_sampling_and_holdout_disjoint(self):
        a, split = sample_masks(12, 96, 42)
        b, _ = sample_masks(12, 96, 42)
        c, _ = sample_masks(12, 96, 43)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertTrue(a[0].all())
        self.assertFalse(a[1].any())
        self.assertEqual(len(np.unique(a, axis=0)), 96)
        self.assertEqual(split, 72)
        self.assertFalse(set(map(tuple, a[:split])).intersection(map(tuple, a[split:])))
        weights = local_weights(a)
        self.assertEqual(weights[0], 1)
        self.assertLess(weights[1], weights[0])

    def test_known_local_regression_sign_and_holdout_fit(self):
        rgb = np.full((32, 32, 3), 255, dtype=np.uint8)
        regions = segment_image(rgb, requested=9, method="grid")

        def model(image):
            arr = np.asarray(image)
            on = np.array([arr[regions == j].mean() > 200 for j in range(9)])
            return {
                "overall_score": 0.2 + 0.4 * on[0] - 0.3 * on[1],
                "attribute": 0.1 + 0.7 * on[2],
                "constant": 0.5,
            }

        evidence = explain_image(
            rgb, regions, model, samples=96, baseline_mode="gray", alpha=1e-6
        )
        np.testing.assert_allclose(
            evidence.coefficients[:3, 0], [0.4, -0.3, 0], atol=1e-5
        )
        np.testing.assert_allclose(evidence.coefficients[:3, 1], [0, 0, 0.7], atol=1e-5)
        self.assertGreater(
            evidence.metrics["overall_score"]["heldout"]["weighted_r2"], 0.999
        )
        self.assertIsNone(evidence.metrics["constant"]["heldout"]["weighted_r2"])
        self.assertLess(
            evidence.metrics["overall_score"]["original_absolute_error"], 1e-5
        )

    def test_bad_inputs(self):
        rgb = sample_image()
        labels = segment_image(rgb, requested=16, method="grid")
        with self.assertRaises(ValueError):
            sample_masks(3, 128, 42)
        with self.assertRaises(ValueError):
            sample_masks(80, 128, 42)
        with self.assertRaises(ValueError):
            explain_image(rgb, labels, lambda _: {"invalid": float("nan")})
        with self.assertRaises(ValueError):
            explain_image(rgb, labels + 1, lambda _: {"value": 0.5})

    def test_overlay_sign_and_zero(self):
        rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
        labels = segment_image(rgb, requested=9, method="grid")
        coefficients = np.zeros(9)
        np.testing.assert_array_equal(render_overlay(rgb, labels, coefficients), rgb)
        coefficients[0] = 1
        coefficients[1] = -1
        out = np.asarray(render_overlay(rgb, labels, coefficients))
        self.assertTrue((out[labels == 0, 1] > out[labels == 0, 0]).all())
        self.assertTrue((out[labels == 1, 0] > out[labels == 1, 1]).all())
        np.testing.assert_array_equal(out[labels == 2], rgb[labels == 2])
        self.assertEqual(render_boundaries(rgb, labels).size, (32, 32))

    def test_artifacts_and_hashes(self):
        rgb = sample_image()
        labels = segment_image(rgb, requested=16, method="grid")
        result = explain_image(
            rgb,
            labels,
            lambda im: {
                "overall_score": float(np.asarray(im).std()),
            },
        )
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            save_outputs(
                output, rgb, result, {"status": "completed"}, ("overall_score",)
            )
            report = json.loads((output / "report.json").read_text())
            for name, digest in report["artifact_sha256"].items():
                self.assertEqual(sha256_file(output / name), digest)
            with np.load(output / "evidence.npz", allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["segments"], labels)
                np.testing.assert_allclose(arrays["predictions"], result.predictions)
            with Image.open(output / "overview.png") as image:
                image.verify()
            with self.assertRaises(FileExistsError):
                save_outputs(output, rgb, result, {}, ("overall_score",))


class FixedSceneTests(unittest.TestCase):
    def test_recorded_scene_and_parity(self):
        response = make_response()
        item = response.results[0]
        record = audit_response(response)["assets"][0]
        observed = {name: 0.0 for name in ATTRIBUTES}
        observed.update(
            {row["attribute_name"]: row["raw_score"] for row in record["attributes"]}
        )
        calls = []

        def inference(image, scene):
            calls.append(scene)
            return {
                "model_name": item.aesthetic_model_name,
                "model_version": item.aesthetic_model_version,
                "scene_index": scene,
                "overall_score": item.overall_aesthetic_score,
                "attributes": observed,
            }

        predictor = SimpleNamespace(
            model_name=item.aesthetic_model_name,
            model_version=item.aesthetic_model_version,
            predict=inference,
        )
        predict, parity, times = make_fixed_scene_predictor(predictor, item, record)
        self.assertEqual(tuple(predict(Image.fromarray(sample_image()))), TARGETS)
        self.assertEqual(set(parity), {"overall_score", "ColorHarmony", "Symmetry"})
        predict(Image.fromarray(sample_image()))
        self.assertEqual(calls, [5, 5])
        self.assertEqual(len(times), 2)
        predictor.model_version = "wrong"
        with self.assertRaises(ValueError):
            make_fixed_scene_predictor(predictor, item, record)
        predictor.model_version = item.aesthetic_model_version
        observed["ColorHarmony"] -= 0.5
        predict, _, _ = make_fixed_scene_predictor(predictor, item, record)
        with self.assertRaisesRegex(ValueError, "differs from stored"):
            predict(Image.fromarray(sample_image()))

    def test_read_target(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "response.json"
            path.write_text(make_response().model_dump_json(), encoding="utf-8")
            item, row, digest = read_target(path, 1)
            self.assertEqual(item.asset_id, row["asset_id"])
            self.assertEqual(digest, sha256_file(path))
            with self.assertRaises(ValueError):
                read_target(path, 0)


if __name__ == "__main__":
    unittest.main()
