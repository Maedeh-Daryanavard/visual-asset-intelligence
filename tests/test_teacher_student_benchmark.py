"""Model-free paired evaluation, metrics and evidence validation."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

for package in ("numpy", "scipy", "sklearn"):
    if importlib.util.find_spec(package) is None:
        raise unittest.SkipTest(f"Optional evaluation dependency missing: {package}")

from pydantic import ValidationError  # noqa: E402

from scripts.benchmark_aesthetic_model import write_json  # noqa: E402
from visual_asset_intelligence.evaluation.ground_truth import (  # noqa: E402
    GroundTruthDataset,
    GroundTruthRecord,
)
from visual_asset_intelligence.evaluation.model_benchmark import (  # noqa: E402
    ATTRIBUTES,
    BenchmarkRow,
    MemoryEvidence,
    ModelBenchmarkRun,
    compare_runs,
    envelope,
    read_run,
    select_samples,
)
from visual_asset_intelligence.mlops.registry import (  # noqa: E402
    DEFAULT_SCENE_CHECKPOINT,
    DEFAULT_STUDENT_CHECKPOINT,
    DEFAULT_TEACHER_CHECKPOINT,
    STUDENT_SOURCE_FILES,
    TEACHER_SOURCE_FILES,
    build_student_record,
    build_teacher_record,
)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in set(TEACHER_SOURCE_FILES) | set(STUDENT_SOURCE_FILES):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# synthetic implementation\n", encoding="utf-8")
        for path, content in (
            (DEFAULT_TEACHER_CHECKPOINT, b"teacher"),
            (DEFAULT_STUDENT_CHECKPOINT, b"student"),
            (DEFAULT_SCENE_CHECKPOINT, b"scene"),
        ):
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        self.teacher_record = build_teacher_record(self.root)
        self.student_record = build_student_record(
            self.root, expected_sha256=hashlib.sha256(b"student").hexdigest()
        )
        records = {}
        for letter, score, label in zip(
            "abcd",
            (0.1, 0.3, 0.5, 0.7),
            ("plant", "plant", "animal", None),
            strict=True,
        ):
            asset = letter * 64
            records[asset] = GroundTruthRecord(
                asset,
                f"{letter}.jpg",
                score,
                dict.fromkeys(ATTRIBUTES, score),
                label,
                "synthetic",
            )
        self.dataset = GroundTruthDataset("9" * 64, records)
        self.manifest = {
            "dataset_name": "AADB",
            "split": "test",
            "samples": [{"asset_id": asset} for asset in records],
        }
        self.samples = select_samples(self.manifest, 42)

    def make_run(self, model):
        student = model == "student"
        rows = []
        for sample in self.samples:
            asset = sample["asset_id"]
            score = self.dataset.records[asset].overall_score
            predicted = score * 0.9 + 0.02 if student else score
            rows.append(
                BenchmarkRow(
                    asset_id=asset,
                    scene_label="plant",
                    scene_index=8,
                    scene_confidence=0.8,
                    overall_score=predicted,
                    attributes=dict.fromkeys(ATTRIBUTES, predicted),
                    decode_ms=2.0,
                    scene_ms=8.0,
                    aesthetic_ms=10.0 if student else 30.0,
                    pipeline_ms=20.0 if student else 40.0,
                )
            )
        return ModelBenchmarkRun(
            model=model,
            registry=self.student_record if student else self.teacher_record,
            manifest_sha256=self.dataset.manifest_sha256,
            benchmark_code_sha256="8" * 64,
            manifest_count=4,
            selection_seed=42,
            warmup_count=1,
            threads=4,
            runtime={"python": "synthetic"},
            aesthetic_parameters=12380876 if student else 45000000,
            scene_parameters=1000,
            image_size=280 if student else 336,
            tta_views=2,
            time_steps=4 if student else None,
            model_load_ms=100.0,
            memory=MemoryEvidence(
                baseline_rss_mib=100.0,
                peak_load_warmup_and_run_rss_mib=250.0 if student else 500.0,
                peak_measured_rss_mib=200.0 if student else 400.0,
                sample_interval_ms=50.0,
            ),
            elapsed_seconds=0.3,
            records=rows,
        )

    def compare(self, teacher=None, student=None):
        return compare_runs(
            teacher or self.make_run("teacher"),
            student or self.make_run("student"),
            self.dataset,
            self.samples,
        )

    def test_seeded_selection_is_order_independent_and_pilot_is_prefix(self):
        reversed_manifest = {
            **self.manifest,
            "samples": list(reversed(self.manifest["samples"])),
        }
        self.assertEqual(self.samples, select_samples(reversed_manifest, 42))
        self.assertEqual(self.samples[:2], select_samples(self.manifest, 42, 2))
        with self.assertRaises(ValueError):
            select_samples(self.manifest, 42, 5)
        with self.assertRaises(ValueError):
            select_samples({**self.manifest, "split": "train"}, 42)

    def test_replay_metrics_and_paired_tradeoff(self):
        output = self.compare()
        self.assertTrue(output["full_manifest"])
        self.assertEqual(output["sample_count"], 4)
        self.assertAlmostEqual(output["teacher"]["quality"]["overall"]["srcc"], 1)
        self.assertAlmostEqual(output["student"]["quality"]["overall"]["plcc"], 1)
        self.assertEqual(output["teacher"]["quality"]["overall"]["mae"], 0)
        self.assertAlmostEqual(output["student"]["quality"]["overall"]["mae"], 0.025)
        self.assertAlmostEqual(output["student"]["quality"]["mean_attribute_srcc"], 1)
        self.assertEqual(output["scene_coverage"], 0.75)
        self.assertAlmostEqual(output["shared_scene_classification"]["accuracy"], 2 / 3)
        per_scene = output["teacher"]["per_reference_scene"]
        self.assertEqual(per_scene["unlabeled"]["count"], 1)
        self.assertIsNone(per_scene["animal"]["overall"]["srcc"])
        self.assertEqual(per_scene["night"]["count"], 0)
        tradeoff = output["tradeoff"]
        self.assertEqual(tradeoff["pipeline_mean_latency_speedup"], 2.0)
        self.assertEqual(tradeoff["aesthetic_mean_latency_speedup"], 3.0)
        self.assertEqual(tradeoff["sampled_measured_peak_rss_reduction_percent"], 50.0)

    def test_mismatched_fairness_settings_rejected(self):
        student = self.make_run("student")
        for update in (
            {"threads": 2},
            {"selection_seed": 2},
            {"manifest_sha256": "0" * 64},
            {"benchmark_code_sha256": "0" * 64},
            {"runtime": {"python": "different"}},
            {"records": list(reversed(student.records))},
        ):
            with self.subTest(update=list(update)), self.assertRaises(ValueError):
                self.compare(student=student.model_copy(update=update))

    def test_differing_scene_prediction_rejected(self):
        student = self.make_run("student")
        row = student.records[0].model_copy(update={"scene_confidence": 0.7})
        with self.assertRaisesRegex(ValueError, "scene predictions"):
            self.compare(
                student=student.model_copy(
                    update={"records": [row, *student.records[1:]]}
                )
            )

    def test_schema_rejects_duplicate_assets_and_inconsistent_timings(self):
        run = self.make_run("student")
        data = run.model_dump(mode="json")
        data["records"][1] = data["records"][0]
        with self.assertRaises(ValidationError):
            ModelBenchmarkRun.model_validate_json(json.dumps(data))
        row = run.records[0].model_dump(mode="json")
        row["pipeline_ms"] = 100.0
        with self.assertRaises(ValidationError):
            BenchmarkRow.model_validate(row)
        row["pipeline_ms"] = 20.0
        row["attributes"]["Symmetry"] = -0.5
        with self.assertRaises(ValidationError):
            BenchmarkRow.model_validate(row)

    def test_native_overall_score_not_clipped(self):
        run = self.make_run("student")
        row = run.records[0].model_dump(mode="json")
        row["overall_score"] = 1.05
        replacement = BenchmarkRow.model_validate(row)
        output = self.compare(
            student=run.model_copy(update={"records": [replacement, *run.records[1:]]})
        )
        self.assertEqual(
            output["student"]["quality"]["overall_outside_unit_interval"], 1
        )

    def test_evidence_roundtrip_and_tamper_detection(self):
        report = self.root / "report.json"
        run = self.make_run("teacher")
        raw = envelope(run)
        write_json(report, raw)
        self.assertEqual(read_run(report), run)
        with self.assertRaises(FileExistsError):
            write_json(report, raw)
        raw["run"]["records"][0]["overall_score"] += 0.1
        write_json(report, raw, overwrite=True)
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            read_run(report)
        report.write_text('{"run": {}, "run": {}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_run(report)
