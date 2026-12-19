"""Saved-evidence reporting tests without database, model, or image dataset."""

import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("XAI evidence reporting requires NumPy.")

import numpy as np  # noqa: E402
from test_xai_attribution import make_response  # noqa: E402

from scripts.evaluate_ranking_xai import run as rank_run  # noqa: E402
from scripts.evaluate_visual_xai import (  # noqa: E402
    TARGETS,
    evaluate_image,
    summarize,
)
from scripts.report_xai_evaluation import (  # noqa: E402
    build_summary,
    run,
    verify_evidence,
    verify_visual,
)
from visual_asset_intelligence.datasets.aadb import (  # noqa: E402
    SCENE_LABELS,
    sha256_file,
)
from visual_asset_intelligence.xai.visual_lime import segment_image  # noqa: E402


class ReportingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.visual = self.root / "visual"
        self.visual.mkdir()
        image = np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        labels = segment_image(image, requested=16, method="grid")

        def predictor(rgb):
            value = float(np.asarray(rgb).std() / 255)
            return {key: value * (i + 1) / 12 for i, key in enumerate(TARGETS)}

        result, evidence = evaluate_image(
            image,
            labels,
            predictor,
            seeds=[42, 43],
            samples=64,
            steps=4,
            random_repeats=2,
        )
        self.config = {
            "seeds": [42, 43],
            "samples": 64,
            "kernel_width": 0.25,
            "random_repeats": 2,
            "selection_seed": 42,
            "threads": 4,
            "random_order_seed": 2027,
            "curve_steps": 4,
        }
        records = []
        for scene in SCENE_LABELS:
            asset_id = hashlib.sha256(scene.encode()).hexdigest()
            path = self.visual / f"{asset_id}.npz"
            np.savez_compressed(
                path,
                segments=labels,
                masks=np.stack([x.masks for x in evidence]),
                predictions=np.stack([x.predictions for x in evidence]),
                weights=np.stack([x.weights for x in evidence]),
                coefficients=np.stack([x.coefficients for x in evidence]),
                intercepts=np.stack([x.intercepts for x in evidence]),
                targets=np.asarray(TARGETS),
            )
            row = {
                **copy.deepcopy(result),
                "asset_id": asset_id,
                "filename": f"{scene}.jpg",
                "reference_scene_label": scene,
                "status": "completed",
                "evidence_file": path.name,
                "evidence_sha256": sha256_file(path),
            }
            records.append(row)
        self.report = {
            "schema_version": 1,
            "status": "completed",
            "manifest_sha256": "a" * 64,
            "config": self.config,
            "sampling_population": {
                "manifest_images": 11,
                "eligible_labeled_images": 10,
                "excluded_missing_reference_scene": 1,
                "eligible_by_scene": {scene: 1 for scene in SCENE_LABELS},
            },
            "selected": [
                {
                    key: row[key]
                    for key in ("asset_id", "filename", "reference_scene_label")
                }
                for row in records
            ],
            "records": records,
            "summary": summarize(records),
            "runtime": {
                "device": "cpu",
                "torch": "synthetic",
                "model_name": "synthetic",
                "model_version": "test-version",
                "scene_checkpoint_sha256": "b" * 64,
                "image_size": 32,
                "tta_views": 1,
                "calibration": {"a": 1.0, "b": 0.0},
            },
            "elapsed_seconds": 1.0,
            "sampled_peak_process_rss_mib": 100.0,
        }
        self.report_path = self.visual / "report.json"
        self.save_report()
        sources = []
        for personalized in (False, True):
            source = self.root / (
                "personalized_response.json"
                if personalized
                else "standard_response.json"
            )
            source.write_text(
                make_response(personalized=personalized).model_dump_json(),
                encoding="utf-8",
            )
            sources.append(source)
        self.ranking_path = self.root / "ranking.json"
        rank_run(sources, self.ranking_path)

    def save_report(self):
        self.report_path.write_text(
            json.dumps(self.report, allow_nan=False), encoding="utf-8"
        )

    def test_complete_replay_and_privacy(self):
        summary = build_summary(self.ranking_path, self.report_path)
        self.assertEqual(len(summary["visual"]["summary"]["targets"]), 12)
        self.assertEqual(len(summary["visual"]["by_scene"]), 10)
        self.assertNotIn(".jpg", json.dumps(summary))
        self.assertNotIn(".npz", json.dumps(summary))

    def test_pilot_is_same_subset(self):
        pilot = copy.deepcopy(self.report)
        pilot["records"] = pilot["records"][:3]
        pilot["selected"] = pilot["selected"][:3]
        pilot["summary"] = summarize(pilot["records"])
        path = self.visual / "pilot.json"
        path.write_text(json.dumps(pilot, allow_nan=False), encoding="utf-8")
        summary = build_summary(self.ranking_path, self.report_path, path)
        self.assertEqual(summary["pilot"]["summary"]["completed_images"], 3)
        pilot["config"]["selection_seed"] += 1
        path.write_text(json.dumps(pilot, allow_nan=False), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Pilot/full config"):
            build_summary(self.ranking_path, self.report_path, path)

    def test_reject_modified_aggregate(self):
        self.report["summary"]["targets"]["overall_score"]["heldout_weighted_mae"][
            "mean"
        ] += 0.1
        self.save_report()
        with self.assertRaisesRegex(ValueError, "Visual aggregate replay"):
            verify_visual(self.report_path, expected_scenes=10)

    def test_reject_modified_evidence(self):
        row = self.report["records"][0]
        with (self.visual / row["evidence_file"]).open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Visual evidence hash"):
            verify_evidence(row, self.config, self.visual)

    def test_reject_modified_fidelity(self):
        row = self.report["records"][0]
        row["seeds"][0]["metrics"]["overall_score"]["heldout"]["weighted_mae"] += 1
        with self.assertRaisesRegex(ValueError, "overall_score.heldout"):
            verify_evidence(row, self.config, self.visual)

    def test_reject_modified_ranking_source(self):
        with (self.root / "standard_response.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "Ranking source hash"):
            build_summary(self.ranking_path, self.report_path)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib optional")
    def test_public_artifacts(self):
        output = self.root / "published"
        run(self.ranking_path, self.report_path, output)
        self.assertEqual(
            {path.name for path in output.iterdir()},
            {
                "summary.json",
                "report.md",
                "target_metrics.csv",
                "scene_metrics.csv",
                "fidelity.png",
                "stability.png",
                "scene_fidelity.png",
                "perturbation_advantage.png",
            },
        )
        self.assertIn("Content", (output / "target_metrics.csv").read_text())


if __name__ == "__main__":
    unittest.main()
