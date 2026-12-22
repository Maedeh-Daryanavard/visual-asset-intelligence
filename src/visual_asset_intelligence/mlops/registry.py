"""Local immutable IAQA pipeline identity and registration.

Registration fingerprints trusted operator-provided files without loading weights.
It does not certify model compatibility, authenticity, or predictive performance.
"""

import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES
from visual_asset_intelligence.models.scene.labels import SCENE_LABELS

DEFAULT_REGISTRY_DIR = Path("outputs/mlops/model_registry")
DEFAULT_TEACHER_CHECKPOINT = Path(
    "weights/iaqa/vit_small_patch14_dinov2_multicol_best.pt"
)
DEFAULT_SCENE_CHECKPOINT = Path("weights/scene/best.pt")
DEFAULT_STUDENT_CHECKPOINT = Path("weights/iaqa/student/deploy_hybrid_snn.pt")
MAX_RECORD_BYTES = 64 * 1024

# Code involved in the v0.4.0 teacher inference pipeline. The list is explicit
# rather than a directory crawl. A new adapter requires its own audited list.
TEACHER_SOURCE_FILES = tuple(
    sorted(
        f"src/visual_asset_intelligence/{name}"
        for name in (
            "ingestion/hashing.py",
            "ingestion/validator.py",
            "models/iaqa/architecture.py",
            "models/iaqa/config.py",
            "models/iaqa/predictor.py",
            "models/iaqa/preprocessing.py",
            "models/scene/classifier.py",
            "models/scene/labels.py",
            "models/scene/preprocessing.py",
            "preprocessing/image.py",
            "schemas/aesthetics.py",
            "services/iaqa_runtime.py",
            "services/iaqa_service.py",
        )
    )
)

# The student descriptor covers the declared scene-classifier composition
# and standalone student inference code, not a serving selection policy.
STUDENT_SOURCE_FILES = tuple(
    sorted(
        f"src/visual_asset_intelligence/{name}"
        for name in (
            "datasets/aadb.py",
            "ingestion/hashing.py",
            "ingestion/validator.py",
            "models/hybrid_student/__init__.py",
            "models/hybrid_student/architecture.py",
            "models/hybrid_student/config.py",
            "models/hybrid_student/predictor.py",
            "models/iaqa/preprocessing.py",
            "models/scene/classifier.py",
            "models/scene/labels.py",
            "models/scene/preprocessing.py",
            "preprocessing/image.py",
            "schemas/aesthetics.py",
            "services/iaqa_service.py",
        )
    )
)

Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$", min_length=64, max_length=64)]
PipelineVersion = Annotated[
    str,
    Field(pattern=r"^pipeline-sha256-[a-f0-9]{64}$", min_length=80, max_length=80),
]
LegacyVersion = Annotated[
    str, Field(pattern=r"^sha256-[a-f0-9]{64}$", min_length=71, max_length=71)
]


class RegistryError(ValueError):
    """Invalid or inconsistent local registry evidence."""


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class FileFingerprint(StrictRecord):
    sha256: Sha256
    size_bytes: int = Field(gt=0)


class SourceFingerprint(StrictRecord):
    path: str
    sha256: Sha256


class TeacherDescriptor(StrictRecord):
    """Declared teacher contract; checkpoint contents are not deserialized."""

    schema_version: int = Field(default=1, ge=1, le=1)
    adapter: Literal["scene-aware-vit-v1"] = "scene-aware-vit-v1"
    model_name: Literal["scene-aware-vit"] = "scene-aware-vit"
    output_contract: Literal["iaqa-native-v1"] = "iaqa-native-v1"
    aesthetic_checkpoint: FileFingerprint
    scene_checkpoint: FileFingerprint
    source_files: tuple[SourceFingerprint, ...]
    attribute_names: tuple[str, ...] = ATTRIBUTES
    scene_labels: tuple[str, ...] = SCENE_LABELS

    @model_validator(mode="after")
    def validate_contract(self):
        if self.aesthetic_checkpoint.sha256 == self.scene_checkpoint.sha256:
            raise ValueError("Aesthetic and scene checkpoint bytes must differ.")
        if tuple(item.path for item in self.source_files) != TEACHER_SOURCE_FILES:
            raise ValueError("Unexpected teacher source-file inventory.")
        if self.attribute_names != ATTRIBUTES or self.scene_labels != SCENE_LABELS:
            raise ValueError("Unexpected teacher output contract.")
        return self

    @property
    def model_version(self) -> str:
        """Existing checkpoint-only identity used in PostgreSQL and XAI."""
        return f"sha256-{self.aesthetic_checkpoint.sha256}"

    @property
    def pipeline_version(self) -> str:
        """Content identifier for the declared model, scene and source files."""
        digest = hashlib.sha256(_canonical(self.model_dump(mode="json"))).hexdigest()
        return f"pipeline-sha256-{digest}"


class StudentDescriptor(StrictRecord):
    """Declared v3 student contract; no model runtime is imported."""

    schema_version: int = Field(default=1, ge=1, le=1)
    adapter: Literal["scene-aware-hybrid-snn-v3"] = "scene-aware-hybrid-snn-v3"
    model_name: Literal["scene-aware-hybrid-snn"] = "scene-aware-hybrid-snn"
    output_contract: Literal["iaqa-native-v1"] = "iaqa-native-v1"
    architecture: Literal["resnet18_2x2_plus_two_IF_head_v3"] = (
        "resnet18_2x2_plus_two_IF_head_v3"
    )
    time_steps: Literal[4] = 4
    student_image_size: Literal[280] = 280
    teacher_image_size: Literal[336] = 336
    tta_views: Literal[2] = 2
    deployment_parameters: Literal[12380876] = 12_380_876
    aesthetic_checkpoint: FileFingerprint
    scene_checkpoint: FileFingerprint
    source_files: tuple[SourceFingerprint, ...]
    attribute_names: tuple[str, ...] = ATTRIBUTES
    scene_labels: tuple[str, ...] = SCENE_LABELS

    @model_validator(mode="after")
    def validate_contract(self):
        if self.aesthetic_checkpoint.sha256 == self.scene_checkpoint.sha256:
            raise ValueError("Aesthetic and scene checkpoint bytes must differ.")
        if tuple(item.path for item in self.source_files) != STUDENT_SOURCE_FILES:
            raise ValueError("Unexpected student source-file inventory.")
        if self.attribute_names != ATTRIBUTES or self.scene_labels != SCENE_LABELS:
            raise ValueError("Unexpected student output contract.")
        return self

    @property
    def model_version(self) -> str:
        return f"sha256-{self.aesthetic_checkpoint.sha256}"

    @property
    def pipeline_version(self) -> str:
        digest = hashlib.sha256(_canonical(self.model_dump(mode="json"))).hexdigest()
        return f"pipeline-sha256-{digest}"


Descriptor = Annotated[
    TeacherDescriptor | StudentDescriptor, Field(discriminator="adapter")
]


class ModelRecord(StrictRecord):
    """Self-verifying record envelope; no checkpoint locations are stored."""

    model_version: LegacyVersion
    pipeline_version: PipelineVersion
    descriptor: Descriptor

    @model_validator(mode="after")
    def verify_identity(self):
        if (
            self.model_version != self.descriptor.model_version
            or self.pipeline_version != self.descriptor.pipeline_version
        ):
            raise ValueError("Record identity does not match its descriptor.")
        return self

    @classmethod
    def from_descriptor(cls, descriptor: TeacherDescriptor | StudentDescriptor):
        return cls(
            model_version=descriptor.model_version,
            pipeline_version=descriptor.pipeline_version,
            descriptor=descriptor,
        )


def _canonical(data: object) -> bytes:
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _stat_identity(info: os.stat_result) -> tuple:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def fingerprint_checkpoint(path: Path) -> FileFingerprint:
    """Hash nonempty regular file bytes without deserializing them."""
    if not path.is_file():
        raise RegistryError(f"Checkpoint is not a regular file: {path}")
    path_before = path.stat()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size <= 0:
            raise RegistryError(f"Checkpoint must be a nonempty regular file: {path}")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    # Compare like stat calls; Windows versions may report different inode
    # information for path-based stat and handle-based fstat.
    if (
        _stat_identity(before) != _stat_identity(after)
        or _stat_identity(path_before) != _stat_identity(path.stat())
        or path_before.st_size != before.st_size
    ):
        raise RegistryError(f"Checkpoint changed while hashing: {path}")
    return FileFingerprint(sha256=digest, size_bytes=before.st_size)


def fingerprint_source(root: Path, relative: str) -> SourceFingerprint:
    # Normalize line endings for equivalent Windows/Linux checkouts.
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise RegistryError(f"Missing or out-of-root source file: {relative}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise RegistryError(f"Empty source file: {relative}")
    return SourceFingerprint(
        path=relative, sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()
    )


def build_teacher_record(
    root: Path,
    checkpoint: Path = DEFAULT_TEACHER_CHECKPOINT,
    scene_checkpoint: Path = DEFAULT_SCENE_CHECKPOINT,
) -> ModelRecord:
    """Capture the current teacher pipeline using trusted local paths.

    Resolve relative checkpoint arguments against the source root. Paths
    never participate in the record identity and are not serialized.
    """
    sources = tuple(fingerprint_source(root, name) for name in TEACHER_SOURCE_FILES)
    descriptor = TeacherDescriptor(
        aesthetic_checkpoint=fingerprint_checkpoint(root / checkpoint),
        scene_checkpoint=fingerprint_checkpoint(root / scene_checkpoint),
        source_files=sources,
    )
    return ModelRecord.from_descriptor(descriptor)


def build_student_record(
    root: Path,
    checkpoint: Path = DEFAULT_STUDENT_CHECKPOINT,
    scene_checkpoint: Path = DEFAULT_SCENE_CHECKPOINT,
    *,
    expected_sha256: str,
) -> ModelRecord:
    """Fingerprint a previously validated, operator-selected student export."""
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha256):
        raise RegistryError("Expected a lowercase student checkpoint SHA256.")
    weight = fingerprint_checkpoint(root / checkpoint)
    if weight.sha256 != expected_sha256:
        raise RegistryError("Student checkpoint SHA256 mismatch.")
    descriptor = StudentDescriptor(
        aesthetic_checkpoint=weight,
        scene_checkpoint=fingerprint_checkpoint(root / scene_checkpoint),
        source_files=tuple(
            fingerprint_source(root, name) for name in STUDENT_SOURCE_FILES
        ),
    )
    return ModelRecord.from_descriptor(descriptor)


def _unique_pairs(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise RegistryError(f"Duplicate registry field: {key}")
        result[key] = value
    return result


class ModelRegistry:
    """Local content-addressed records, published once without replacement."""

    def __init__(self, directory: Path = DEFAULT_REGISTRY_DIR):
        self.directory = Path(directory)

    def _record_path(self, pipeline_version: str) -> Path:
        if not re.fullmatch(r"pipeline-sha256-[a-f0-9]{64}", pipeline_version):
            raise RegistryError("Invalid pipeline version.")
        return self.directory / f"{pipeline_version}.json"

    def get(self, pipeline_version: str) -> ModelRecord:
        path = self._record_path(pipeline_version)
        if path.is_symlink() or not path.is_file():
            raise RegistryError("Registry record is missing or not a regular file.")
        with path.open("rb") as stream:
            raw = stream.read(MAX_RECORD_BYTES + 1)
        if len(raw) > MAX_RECORD_BYTES:
            raise RegistryError("Registry record exceeds the size limit.")
        data = json.loads(raw, object_pairs_hook=_unique_pairs)
        record = ModelRecord.model_validate_json(_canonical(data), strict=True)
        if record.pipeline_version != pipeline_version:
            raise RegistryError("Registry filename does not match record identity.")
        return record

    def list_records(self) -> tuple[ModelRecord, ...]:
        """Read all records deterministically; never silently skip corrupt JSON."""
        if not self.directory.exists():
            return ()
        if not self.directory.is_dir():
            raise RegistryError("Registry directory is not a directory.")
        return tuple(
            self.get(path.stem) for path in sorted(self.directory.glob("*.json"))
        )

    def register(self, record: ModelRecord) -> Literal["created", "unchanged"]:
        """Idempotent insert; refuse to replace even a corrupt existing record."""
        # Revalidate even objects made with Pydantic model_construct/copy.
        record = ModelRecord.model_validate_json(record.model_dump_json(), strict=True)
        path = self._record_path(record.pipeline_version)
        self.directory.mkdir(parents=True, exist_ok=True)
        if path.exists() or path.is_symlink():
            if self.get(record.pipeline_version) != record:
                raise RegistryError("Conflicting existing registry record.")
            return "unchanged"

        content = _canonical(record.model_dump(mode="json")) + b"\n"
        if len(content) > MAX_RECORD_BYTES:
            raise RegistryError("Registry record exceeds the size limit.")
        # Publish a fully written file with an exclusive hard link. On filesystems
        # without hard-link support, fail rather than risk replacing old evidence.
        with tempfile.NamedTemporaryFile(
            dir=self.directory, prefix=".registry-", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if self.get(record.pipeline_version) != record:
                    raise RegistryError("Conflicting existing registry record.")
                return "unchanged"
        finally:
            temporary.unlink(missing_ok=True)
        return "created"

    def verify(self, expected: str, current: ModelRecord) -> ModelRecord:
        """Verify current files against an existing pinned record; never write."""
        recorded = self.get(expected)
        if recorded != current:
            raise RegistryError("Current pipeline differs from the pinned record.")
        return recorded
