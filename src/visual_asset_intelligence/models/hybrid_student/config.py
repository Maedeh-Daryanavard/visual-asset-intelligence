"""Strict configuration for the verified VIT-teacher-SNN-3 deployment format."""

from collections.abc import Mapping
from dataclasses import dataclass

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES, SCENE_LABELS

ARCHITECTURE = "resnet18_2x2_plus_two_IF_head_v3"
MODEL_NAME = "scene-aware-hybrid-snn"
EXPECTED_PARAMETERS = 12_380_876
ATTRIBUTE_SCALES = {
    name: "0-1" if name in ("Repetition", "Symmetry") else "-1-1" for name in ATTRIBUTES
}


@dataclass(frozen=True)
class StudentConfig:
    """The tested v3 inference contract, not arbitrary architecture overrides."""

    student_size: int = 280
    teacher_size: int = 336
    time_steps: int = 4
    tta_views: int = 2
    num_scenes: int = len(SCENE_LABELS)
    attributes: tuple[str, ...] = ATTRIBUTES

    @classmethod
    def from_checkpoint(cls, checkpoint: Mapping) -> "StudentConfig":
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Expected a deployment checkpoint mapping.")
        for key, expected in (("architecture", ARCHITECTURE), ("mode", "snn")):
            if checkpoint.get(key) != expected:
                raise ValueError(f"Unsupported student {key}.")
        run = checkpoint.get("run_config")
        teacher = checkpoint.get("teacher_config")
        if not isinstance(run, Mapping) or not isinstance(teacher, Mapping):
            raise ValueError("Missing student or teacher configuration.")
        expected = cls()
        for source, key, value in (
            (checkpoint, "T", expected.time_steps),
            (run, "student_size", expected.student_size),
            (run, "tta_views", expected.tta_views),
            (teacher, "img_size", expected.teacher_size),
            (teacher, "num_scenes", expected.num_scenes),
        ):
            actual = source.get(key)
            if type(actual) is not int or actual != value:
                raise ValueError(f"Unsupported student configuration: {key}.")
        for value in (checkpoint.get("attributes"), teacher.get("attr_cols")):
            if not isinstance(value, (tuple, list)) or tuple(value) != ATTRIBUTES:
                raise ValueError("Unexpected student attribute ordering.")
        if teacher.get("attribute_scales") != ATTRIBUTE_SCALES:
            raise ValueError("Unexpected student native attribute scales.")
        if not isinstance(checkpoint.get("model"), Mapping):
            raise ValueError("Missing deployment state dictionary.")
        return expected
