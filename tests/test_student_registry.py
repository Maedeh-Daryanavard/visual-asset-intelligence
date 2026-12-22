"""Model-free mixed-registry compatibility and Student identity checks."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from pydantic import ValidationError

from scripts.manage_model_registry import main
from visual_asset_intelligence.mlops.registry import (
    DEFAULT_SCENE_CHECKPOINT,
    DEFAULT_STUDENT_CHECKPOINT,
    DEFAULT_TEACHER_CHECKPOINT,
    STUDENT_SOURCE_FILES,
    TEACHER_SOURCE_FILES,
    ModelRecord,
    ModelRegistry,
    RegistryError,
    StudentDescriptor,
    TeacherDescriptor,
    build_student_record,
    build_teacher_record,
)
from visual_asset_intelligence.models.hybrid_student.config import (
    ARCHITECTURE,
    EXPECTED_PARAMETERS,
    MODEL_NAME,
    StudentConfig,
)


class StudentRegistryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "source"
        for name in set(TEACHER_SOURCE_FILES) | set(STUDENT_SOURCE_FILES):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# synthetic implementation\n", encoding="utf-8")
        for path, content in (
            (DEFAULT_TEACHER_CHECKPOINT, b"teacher"),
            (DEFAULT_SCENE_CHECKPOINT, b"scene"),
            (DEFAULT_STUDENT_CHECKPOINT, b"student"),
        ):
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        self.digest = hashlib.sha256(b"student").hexdigest()
        self.registry = ModelRegistry(Path(temporary.name) / "registry")

    def student(self):
        return build_student_record(self.root, expected_sha256=self.digest)

    def test_existing_teacher_record_remains_byte_identical(self):
        teacher = build_teacher_record(self.root)
        # Reconstruct the historical, pre-union envelope directly.
        old = {
            "descriptor": teacher.descriptor.model_dump(mode="json"),
            "model_version": teacher.model_version,
            "pipeline_version": teacher.pipeline_version,
        }
        descriptor_json = json.dumps(
            old["descriptor"],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        self.assertEqual(
            teacher.pipeline_version,
            "pipeline-sha256-" + hashlib.sha256(descriptor_json).hexdigest(),
        )
        raw = (
            json.dumps(
                old, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ).encode()
            + b"\n"
        )
        self.registry.directory.mkdir()
        original_path = self.registry.directory / f"{teacher.pipeline_version}.json"
        original_path.write_bytes(raw)
        self.assertIsInstance(
            self.registry.get(teacher.pipeline_version).descriptor, TeacherDescriptor
        )
        student = self.student()
        self.assertEqual(self.registry.register(student), "created")
        self.assertEqual(self.registry.register(student), "unchanged")
        self.assertEqual(self.registry.register(teacher), "unchanged")
        self.assertEqual(original_path.read_bytes(), raw)
        self.assertEqual(
            {r.model_version for r in self.registry.list_records()},
            {teacher.model_version, student.model_version},
        )
        self.assertIsInstance(
            self.registry.get(student.pipeline_version).descriptor, StudentDescriptor
        )
        self.assertEqual(
            self.registry.verify(student.pipeline_version, student), student
        )
        with self.assertRaises(RegistryError):
            self.registry.verify(student.pipeline_version, teacher)

    def test_student_contract_matches_inference(self):
        student = self.student()
        descriptor = student.descriptor
        config = StudentConfig()
        self.assertEqual(student.model_version, "sha256-" + self.digest)
        self.assertEqual(descriptor.architecture, ARCHITECTURE)
        self.assertEqual(descriptor.model_name, MODEL_NAME)
        self.assertEqual(descriptor.deployment_parameters, EXPECTED_PARAMETERS)
        self.assertEqual(descriptor.time_steps, config.time_steps)
        self.assertEqual(descriptor.tta_views, config.tta_views)
        self.assertEqual(descriptor.student_image_size, config.student_size)
        self.assertEqual(descriptor.teacher_image_size, config.teacher_size)
        self.assertEqual(descriptor.attribute_names, config.attributes)
        self.assertNotIn(str(self.root), student.model_dump_json())

    def test_student_source_change_does_not_change_teacher(self):
        teacher = build_teacher_record(self.root)
        student = self.student()
        self.registry.register(student)
        private_source = next(
            name
            for name in STUDENT_SOURCE_FILES
            if name.endswith("/hybrid_student/architecture.py")
        )
        (self.root / private_source).write_text(
            "# new student code\n", encoding="utf-8"
        )
        changed = self.student()
        self.assertEqual(teacher, build_teacher_record(self.root))
        self.assertEqual(student.model_version, changed.model_version)
        self.assertNotEqual(student.pipeline_version, changed.pipeline_version)
        with self.assertRaises(RegistryError):
            self.registry.verify(student.pipeline_version, changed)

    def test_shared_checkpoint_changes_both_pipelines(self):
        teacher = build_teacher_record(self.root)
        student = self.student()
        (self.root / DEFAULT_SCENE_CHECKPOINT).write_bytes(b"new scene")
        self.assertNotEqual(
            teacher.pipeline_version, build_teacher_record(self.root).pipeline_version
        )
        self.assertNotEqual(student.pipeline_version, self.student().pipeline_version)
        self.assertEqual(student.model_version, self.student().model_version)

    def test_checkpoint_pin_and_missing_source(self):
        for digest in ("0" * 64, "not-a-hash"):
            with self.subTest(digest=digest), self.assertRaises(RegistryError):
                build_student_record(self.root, expected_sha256=digest)
        (self.root / STUDENT_SOURCE_FILES[0]).unlink()
        with self.assertRaisesRegex(RegistryError, "source file"):
            self.student()

    def test_tampered_descriptor_rejected(self):
        student = self.student()
        for key, value in (
            ("adapter", "unknown"),
            ("model_name", "scene-aware-vit"),
            ("time_steps", 8),
            ("tta_views", 1),
            ("source_files", []),
            ("scene_labels", []),
        ):
            with self.subTest(key=key):
                data = student.model_dump(mode="json")
                data["descriptor"][key] = value
                with self.assertRaises(ValidationError):
                    ModelRecord.model_validate_json(json.dumps(data), strict=True)

    def test_cli_registration_and_verification(self):
        base = ["--registry-dir", str(self.registry.directory)]
        args = ["--root", str(self.root), "--expected-sha256", self.digest]
        for command, expected in (
            ("register-student", "created"),
            ("register-student", "unchanged"),
            ("verify-student", "verified"),
        ):
            with redirect_stdout(io.StringIO()) as stdout:
                extra = (
                    ["--pipeline-version", self.student().pipeline_version]
                    if command == "verify-student"
                    else []
                )
                main(base + [command] + args + extra)
            self.assertEqual(json.loads(stdout.getvalue())["status"], expected)


if __name__ == "__main__":
    unittest.main()
