"""Synthetic stability and perturbation-curve tests (no weights required)."""

import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("NumPy is optional.") from exc

from visual_asset_intelligence.xai.visual_evaluation import (  # noqa: E402
    coefficient_stability,
    curve,
    evaluate_curves,
)


class VisualEvaluationTests(unittest.TestCase):
    def test_exact_and_reversed(self):
        x = [4, -3, 2, 1]
        same = coefficient_stability(x, x, top_k=2)
        self.assertAlmostEqual(same["spearman_signed"], 1)
        self.assertEqual(same["top_k_absolute_jaccard"], 1)
        self.assertEqual(same["sign_agreement"], 1)
        opposite = coefficient_stability(x, [-v for v in x], top_k=2)
        self.assertAlmostEqual(opposite["spearman_signed"], -1)
        self.assertEqual(opposite["sign_agreement"], 0)

    def test_undefined_and_ties(self):
        empty = coefficient_stability([0, 0], [0, 0])
        self.assertTrue(
            all(
                empty[k] is None
                for k in ("spearman_signed", "top_k_absolute_jaccard", "sign_agreement")
            )
        )
        tied = coefficient_stability([1, 1, 2], [2, 2, 4])
        self.assertAlmostEqual(tied["spearman_signed"], 1)

    def test_additive_model(self):
        weights = np.array([4.0, 2.0, 1.0, -1.0])

        def score_mask(mask):
            return float(mask @ weights)

        result = evaluate_curves(weights, score_mask, [np.array([3, 2, 1, 0])], steps=4)
        self.assertGreater(result["deletion_advantage"], 0)
        self.assertGreater(result["insertion_advantage"], 0)
        points = result["ranked"]["points"]
        self.assertEqual(points[0]["insertion"], 0)
        self.assertEqual(points[0]["deletion"], 6)
        self.assertEqual(points[-1]["insertion"], 6)
        self.assertEqual(points[-1]["deletion"], 0)
        self.assertEqual(points[-1]["fraction"], 1)

    def test_invalid_permutation(self):
        with self.assertRaises(ValueError):
            curve([0, 0], sum)

    def test_reject_different_shapes(self):
        with self.assertRaises(ValueError):
            coefficient_stability([1, 2], [1, 2, 3])


class VisualExperimentTests(unittest.TestCase):
    def test_stratified_selection_order_and_pilot(self):
        from scripts.evaluate_visual_xai import select_assets

        samples = [
            {"reference_scene_label": label, "asset_id": f"{label}-{i}"}
            for label in ("animal", "landscape", "night")
            for i in range(3)
        ]
        full = select_assets(samples, seed=42, scene_limit=3)
        pilot = select_assets(samples[::-1], seed=42, scene_limit=2)
        self.assertEqual(full[:2], pilot)
        self.assertEqual(len({row["reference_scene_label"] for row in full}), 3)

    def test_missing_reference_labels_are_counted_and_excluded(self):
        from scripts.evaluate_visual_xai import sampling_population, select_assets

        samples = [
            {"reference_scene_label": "animal", "asset_id": "a"},
            {"reference_scene_label": None, "asset_id": "b"},
            {"reference_scene_label": "night", "asset_id": "c"},
            {"reference_scene_label": None, "asset_id": "d"},
        ]
        result = sampling_population(samples)
        self.assertEqual(result["manifest_images"], 4)
        self.assertEqual(result["eligible_labeled_images"], 2)
        self.assertEqual(result["excluded_missing_reference_scene"], 2)
        self.assertEqual(result["eligible_by_scene"]["animal"], 1)
        self.assertEqual(result["eligible_by_scene"]["landscape"], 0)
        selected = select_assets(samples, seed=42, scene_limit=2)
        self.assertEqual({row["asset_id"] for row in selected}, {"a", "c"})
        self.assertEqual(
            selected[:1], select_assets(samples[::-1], seed=42, scene_limit=1)
        )
        with self.assertRaisesRegex(ValueError, "fewer populated scenes"):
            select_assets(samples, seed=42, scene_limit=3)

    def test_invalid_non_null_reference_label_is_not_silently_excluded(self):
        from scripts.evaluate_visual_xai import sampling_population, select_assets

        samples = [
            {"reference_scene_label": "typo", "asset_id": "a"},
            {"reference_scene_label": None, "asset_id": "b"},
        ]
        with self.assertRaisesRegex(ValueError, "Unknown reference scene"):
            sampling_population(samples)
        with self.assertRaisesRegex(ValueError, "Unknown reference scene"):
            select_assets(samples, seed=42, scene_limit=1)

    def test_end_to_end_synthetic_image(self):
        from scripts.evaluate_visual_xai import TARGETS, evaluate_image, summarize
        from visual_asset_intelligence.xai.visual_lime import segment_image

        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        labels = segment_image(image, requested=16, method="grid")

        def predict(rgb):
            value = float(np.asarray(rgb).std() / 255)
            return {target: value for target in TARGETS}

        record, evidences = evaluate_image(
            image,
            labels,
            predict,
            seeds=[42, 43],
            samples=64,
            steps=4,
            random_repeats=2,
        )
        self.assertEqual(len(evidences), 2)
        self.assertEqual(len(record["stability"]), 1)
        self.assertGreaterEqual(record["stability"][0]["shared_masks"], 2)
        self.assertGreater(record["cached_calls"], 0)
        self.assertEqual(len(record["seeds"][0]["curves"]), 3)
        report = summarize([dict(record, status="completed")])
        self.assertEqual(report["completed_images"], 1)
        self.assertEqual(report["model_calls"], record["model_calls"])
        self.assertEqual(
            report["targets"]["overall_score"]["heldout_weighted_mae"]["defined_count"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
