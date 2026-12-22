"""The deployment metadata can be checked without importing any ML backend."""

import copy
import unittest

from visual_asset_intelligence.datasets.aadb import ATTRIBUTES
from visual_asset_intelligence.models.hybrid_student.config import (
    ARCHITECTURE,
    ATTRIBUTE_SCALES,
    StudentConfig,
)


def valid_metadata():
    return {
        "architecture": ARCHITECTURE,
        "mode": "snn",
        "T": 4,
        "run_config": {"student_size": 280, "tta_views": 2},
        "teacher_config": {
            "img_size": 336,
            "num_scenes": 10,
            "attr_cols": list(ATTRIBUTES),
            "attribute_scales": dict(ATTRIBUTE_SCALES),
        },
        "attributes": list(ATTRIBUTES),
        "model": {},
    }


class StudentConfigTests(unittest.TestCase):
    def test_verified_configuration(self):
        result = StudentConfig.from_checkpoint(valid_metadata())
        self.assertEqual(result, StudentConfig())

    def test_reject_incompatible_checkpoint(self):
        original = valid_metadata()
        for key, value in (
            ("mode", "ann"),
            ("architecture", "another"),
            ("T", 8),
            ("T", 4.0),
            ("T", True),
            ("attributes", list(reversed(ATTRIBUTES))),
            ("model", None),
            ("run_config", None),
        ):
            with self.subTest(key=key, value=value):
                payload = copy.deepcopy(original)
                payload[key] = value
                with self.assertRaises(ValueError):
                    StudentConfig.from_checkpoint(payload)

    def test_reject_inconsistent_nested_metadata(self):
        for parent, key, value in (
            ("run_config", "student_size", 336),
            ("run_config", "tta_views", 1),
            ("teacher_config", "img_size", 280),
            ("teacher_config", "num_scenes", 9),
            ("teacher_config", "attr_cols", list(reversed(ATTRIBUTES))),
            ("teacher_config", "attribute_scales", {}),
        ):
            with self.subTest(key=key):
                payload = valid_metadata()
                payload[parent][key] = value
                with self.assertRaises(ValueError):
                    StudentConfig.from_checkpoint(payload)


if __name__ == "__main__":
    unittest.main()
