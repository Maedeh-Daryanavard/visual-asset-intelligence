"""Model-free lifecycle tests using synthetic checkpoint bytes."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from scripts.manage_model_registry import main
from visual_asset_intelligence.mlops.registry import (
    DEFAULT_SCENE_CHECKPOINT,
    DEFAULT_TEACHER_CHECKPOINT,
    MAX_RECORD_BYTES,
    TEACHER_SOURCE_FILES,
    ModelRegistry,
    RegistryError,
    build_teacher_record,
)

INVALID_RECORD = ValueError


class ModelRegistryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "source"
        self.root.mkdir()
        for name in TEACHER_SOURCE_FILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# fake source\n", encoding="utf-8")
        self.checkpoint = self.root / DEFAULT_TEACHER_CHECKPOINT
        self.scene = self.root / DEFAULT_SCENE_CHECKPOINT
        for path, content in (
            (self.checkpoint, b"teacher bytes"),
            (self.scene, b"scene bytes"),
        ):
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
        self.registry = ModelRegistry(Path(temporary.name) / "registry")

    def current(self):
        return build_teacher_record(self.root)

    def test_registration_is_idempotent_and_preserves_record_bytes(self):
        record = self.current()
        self.assertEqual(self.registry.list_records(), ())
        self.assertFalse(self.registry.directory.exists())
        self.assertEqual(self.registry.register(record), "created")
        path = self.registry.directory / f"{record.pipeline_version}.json"
        before = path.read_bytes()
        mtime = path.stat().st_mtime_ns
        self.assertEqual(self.registry.register(record), "unchanged")
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(path.stat().st_mtime_ns, mtime)
        self.assertEqual(self.registry.get(record.pipeline_version), record)
        self.assertEqual(self.registry.list_records(), (record,))
        self.assertEqual(self.registry.verify(record.pipeline_version, record), record)
        self.assertEqual(list(self.registry.directory.iterdir()), [path])

    def test_identity_matches_existing_checkpoint_version(self):
        record = self.current()
        expected = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.assertEqual(record.model_version, f"sha256-{expected}")
        self.assertEqual(record.descriptor.aesthetic_checkpoint.size_bytes, 13)
        self.assertTrue(record.pipeline_version.startswith("pipeline-sha256-"))
        self.assertNotIn(str(self.root), record.model_dump_json())

    def test_same_bytes_and_normalized_source_survive_relocation(self):
        record = self.current()
        relocated = self.root.parent / "relocated"
        shutil.copytree(self.root, relocated)
        for name in TEACHER_SOURCE_FILES:
            (relocated / name).write_bytes(b"# fake source\r\n")
        self.assertEqual(build_teacher_record(relocated), record)
        self.assertEqual(
            build_teacher_record(relocated, self.checkpoint, self.scene), record
        )

    def test_scene_change_changes_pipeline_but_not_legacy_version(self):
        original = self.current()
        self.registry.register(original)
        self.scene.write_bytes(b"new scene bytes")
        current = self.current()
        self.assertEqual(current.model_version, original.model_version)
        self.assertNotEqual(current.pipeline_version, original.pipeline_version)
        with self.assertRaisesRegex(RegistryError, "differs"):
            self.registry.verify(original.pipeline_version, current)
        self.assertEqual(self.registry.list_records(), (original,))
        self.assertEqual(self.registry.register(current), "created")
        self.assertEqual(len(self.registry.list_records()), 2)

    def test_code_change_changes_pipeline_but_not_legacy_version(self):
        original = self.current()
        path = self.root / TEACHER_SOURCE_FILES[0]
        path.write_text("# changed source\n", encoding="utf-8")
        current = self.current()
        self.assertEqual(current.model_version, original.model_version)
        self.assertNotEqual(current.pipeline_version, original.pipeline_version)

    def test_teacher_bytes_change_both_versions(self):
        original = self.current()
        self.checkpoint.write_bytes(b"other teacher bytes")
        current = self.current()
        self.assertNotEqual(current.model_version, original.model_version)
        self.assertNotEqual(current.pipeline_version, original.pipeline_version)

    def test_missing_empty_and_identical_checkpoints_rejected(self):
        self.checkpoint.unlink()
        with self.assertRaises(RegistryError):
            self.current()
        self.checkpoint.write_bytes(b"")
        with self.assertRaises(RegistryError):
            self.current()
        self.checkpoint.write_bytes(self.scene.read_bytes())
        with self.assertRaises(ValidationError):
            self.current()
        self.assertFalse(self.registry.directory.exists())

    def test_missing_source_rejected(self):
        (self.root / TEACHER_SOURCE_FILES[0]).unlink()
        with self.assertRaisesRegex(RegistryError, "source file"):
            self.current()

    def test_modified_record_is_rejected_without_overwrite(self):
        record = self.current()
        self.registry.register(record)
        path = self.registry.directory / f"{record.pipeline_version}.json"
        data = json.loads(path.read_bytes())
        data["descriptor"]["scene_checkpoint"]["sha256"] = "0" * 64
        tampered = json.dumps(data).encode()
        path.write_bytes(tampered)
        with self.assertRaises(INVALID_RECORD):
            self.registry.get(record.pipeline_version)
        with self.assertRaises(INVALID_RECORD):
            self.registry.register(record)
        with self.assertRaises(INVALID_RECORD):
            self.registry.list_records()
        self.assertEqual(path.read_bytes(), tampered)

    def test_malformed_and_oversized_records_rejected(self):
        record = self.current()
        self.registry.register(record)
        path = self.registry.directory / f"{record.pipeline_version}.json"
        valid = record.model_dump_json()
        for data in (
            b"{",
            b"x" * (MAX_RECORD_BYTES + 1),
            ('{"model_version":"duplicate",' + valid[1:]).encode(),
            ('{"extra":1,' + valid[1:]).encode(),
        ):
            with self.subTest(data=data[:30]):
                path.write_bytes(data)
                with self.assertRaises(INVALID_RECORD):
                    self.registry.get(record.pipeline_version)

    def test_filename_and_traversal_rejected(self):
        record = self.current()
        self.registry.register(record)
        other = "pipeline-sha256-" + "0" * 64
        path = self.registry.directory / f"{other}.json"
        path.write_text(record.model_dump_json(), encoding="utf-8")
        with self.assertRaisesRegex(RegistryError, "filename"):
            self.registry.get(other)
        with self.assertRaisesRegex(RegistryError, "Invalid pipeline version"):
            self.registry.get("../outside")

    def test_constructed_invalid_record_rejected(self):
        record = self.current().model_copy(update={"model_version": "wrong"})
        with self.assertRaises(ValidationError):
            self.registry.register(record)
        self.assertFalse(self.registry.directory.exists())

    def test_cli_register_list_verify_show(self):
        prefix = ["--registry-dir", str(self.registry.directory)]

        def run(*args):
            output = io.StringIO()
            with redirect_stdout(output):
                main(prefix + list(args))
            return json.loads(output.getvalue())

        self.assertEqual(run("list"), {"records": []})
        created = run("register-teacher", "--root", str(self.root))
        self.assertEqual(created["status"], "created")
        version = created["record"]["pipeline_version"]
        unchanged = run("register-teacher", "--root", str(self.root))
        self.assertEqual(unchanged["status"], "unchanged")
        verified = run(
            "verify-teacher", "--root", str(self.root), "--pipeline-version", version
        )
        self.assertEqual(verified["status"], "verified")
        self.assertEqual(
            run("show", "--pipeline-version", version)["record"], created["record"]
        )
        self.assertEqual(run("list")["records"], [created["record"]])

    def test_failed_publication_leaves_no_record_or_temporary_file(self):
        record = self.current()
        with patch(
            "visual_asset_intelligence.mlops.registry.os.link",
            side_effect=OSError("Hard link unavailable"),
        ):
            with self.assertRaises(OSError):
                self.registry.register(record)
        self.assertEqual(list(self.registry.directory.iterdir()), [])

    def test_import_needs_no_ml_or_database_runtime(self):
        command = (
            "import sys; import visual_asset_intelligence.mlops.registry; "
            "assert not any(x in sys.modules for x in "
            "('torch', 'torchvision', 'mlflow', 'sqlalchemy', 'qdrant_client'))"
        )
        subprocess.run([sys.executable, "-c", command], check=True)


if __name__ == "__main__":
    unittest.main()
