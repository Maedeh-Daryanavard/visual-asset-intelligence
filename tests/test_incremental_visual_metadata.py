"""Offline incremental planning and interruption/resume tests."""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from PIL import Image

from visual_asset_intelligence.generation.incremental_metadata import (
    build_plan,
    execute_plan,
    read_verified_image,
    select_scope,
)


def samples(count=5):
    return [{"asset_id": str(i), "filename": f"{i}.jpg"} for i in range(count)]


class IncrementalMetadataTests(unittest.TestCase):
    def setUp(self):
        self.samples = samples()
        self.ids = {sample["asset_id"] for sample in self.samples}

    def test_limit_has_stable_manifest_order(self):
        manifest = {"samples": self.samples}
        self.assertEqual(select_scope(manifest, limit=2), tuple(self.samples[:2]))
        self.assertEqual(select_scope(manifest, all_assets=True), tuple(self.samples))

    def test_invalid_selection(self):
        manifest = {"samples": self.samples}
        for options in (
            {},
            {"limit": 0},
            {"limit": 6},
            {"limit": 1, "all_assets": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                select_scope(manifest, **options)

    def test_cached_and_capped_pending(self):
        plan = build_plan(
            self.samples, catalog_ids=self.ids, covered_ids={"1", "3"}, max_new=2
        )
        self.assertEqual([x["asset_id"] for x in plan.cached], ["1", "3"])
        self.assertEqual([x["asset_id"] for x in plan.scheduled], ["0", "2"])
        self.assertEqual([x["asset_id"] for x in plan.deferred], ["4"])
        self.assertEqual(plan.selected_count, 5)

    def test_missing_catalog_asset_refused(self):
        with self.assertRaisesRegex(ValueError, "Missing catalog assets"):
            build_plan(self.samples, catalog_ids={"0"}, covered_ids=set(), max_new=2)

    def test_no_inference_for_fully_cached_scope(self):
        plan = build_plan(
            self.samples, catalog_ids=self.ids, covered_ids=self.ids, max_new=2
        )
        process = Mock()
        outcomes = []
        execute_plan(plan, process, outcomes)
        process.assert_not_called()
        self.assertEqual(outcomes, [])

    def test_fail_fast_and_resume(self):
        plan = build_plan(
            self.samples, catalog_ids=self.ids, covered_ids={"0"}, max_new=4
        )
        committed = {"0"}

        def process(sample):
            if sample["asset_id"] == "2":
                raise RuntimeError("Injected generation failure")
            committed.add(sample["asset_id"])
            return True

        outcomes = []
        with self.assertRaises(RuntimeError):
            execute_plan(plan, process, outcomes)
        self.assertEqual(committed, {"0", "1"})
        self.assertEqual([r["status"] for r in outcomes], ["inserted", "failed"])
        retry = build_plan(
            self.samples, catalog_ids=self.ids, covered_ids=committed, max_new=4
        )
        self.assertEqual([r["asset_id"] for r in retry.scheduled], ["2", "3", "4"])

    def test_duplicate_and_invalid_coverage_refused(self):
        with self.assertRaises(ValueError):
            build_plan(
                self.samples + self.samples,
                catalog_ids=self.ids,
                covered_ids=set(),
                max_new=1,
            )
        with self.assertRaises(ValueError):
            build_plan(
                self.samples, catalog_ids=self.ids, covered_ids={"other"}, max_new=1
            )
        with self.assertRaises(ValueError):
            build_plan(self.samples, catalog_ids=self.ids, covered_ids=set(), max_new=0)

    def test_concurrent_idempotent_insert(self):
        plan = build_plan(
            self.samples, catalog_ids=self.ids, covered_ids=set(), max_new=1
        )
        outcomes = []
        execute_plan(plan, lambda _sample: False, outcomes)
        self.assertEqual(outcomes[0]["status"], "unchanged")

    def test_cli_cached_scope_and_plan_only_do_not_resolve_model(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "extract_visual_metadata_incremental.py"
        )
        spec = importlib.util.spec_from_file_location("incremental_cli", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        repo = Mock()
        session = MagicMock()
        create_session = Mock(return_value=session)
        modules = {
            "visual_asset_intelligence.database.session": SimpleNamespace(
                create_session=create_session,
            ),
            (
                "visual_asset_intelligence.database.repositories."
                "visual_metadata_repository"
            ): SimpleNamespace(VisualMetadataRepository=Mock(return_value=repo)),
        }
        repo.catalog_asset_ids.return_value = self.ids
        manifest = {
            "split": "test",
            "manifest_sha256": "a" * 64,
            "samples": self.samples,
        }
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                manifest=Path("manifest.json"),
                output=Path(directory) / "report.json",
                limit=None,
                per_scene=None,
                all_assets=True,
                seed=42,
                model="500m",
                max_new=2,
                threads=4,
                plan_only=False,
            )
            with (
                patch.dict(sys.modules, modules),
                patch.object(module, "verify_manifest", return_value=manifest),
                patch.object(module, "verify_database"),
                patch.object(module, "resolve_snapshot") as resolve,
                patch.object(module, "extract_metadata") as extract,
            ):
                repo.covered_asset_ids.return_value = self.ids
                module.run(args)
                report = json.loads(args.output.read_text())
                self.assertEqual(report["cached"], 5)
                self.assertEqual(report["inserted"], 0)
                self.assertFalse(report["inference_attempted"])
                args.plan_only = True
                repo.covered_asset_ids.return_value = {"0"}
                module.run(args)
                report = json.loads(args.output.read_text())
                self.assertEqual(report["status"], "planned")
                self.assertEqual(report["scheduled"], 2)
                self.assertEqual(report["deferred"], 2)
                self.assertEqual(report["inserted"], 0)
                resolve.assert_not_called()
                extract.assert_not_called()
                repo.save_batch.assert_not_called()

    def test_reverify_image_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data/raw/images/sample.png"
            path.parent.mkdir(parents=True)
            buffer = BytesIO()
            with Image.new("RGB", (8, 8), "blue") as image:
                image.save(buffer, format="PNG")
            data = buffer.getvalue()
            path.write_bytes(data)
            sample = {
                "asset_id": hashlib.sha256(data).hexdigest(),
                "filename": path.name,
                "relative_path": path.relative_to(root).as_posix(),
            }
            self.assertEqual(read_verified_image(sample, root).data, data)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Image bytes changed"):
                read_verified_image(sample, root)


if __name__ == "__main__":
    unittest.main()
