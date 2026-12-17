"""Offline tests: validate reports without a database or model weights."""

import copy
import unittest

from visual_asset_intelligence.datasets.aadb import SCENE_LABELS
from visual_asset_intelligence.generation.metadata_import import (
    caption_budget_status,
    evidence_identity,
    validate_report,
)
from visual_asset_intelligence.generation.smolvlm import (
    IMAGE_EDGE,
    MODEL_500_ID,
    MODEL_500_REVISION,
)
from visual_asset_intelligence.generation.visual_metadata import PROMPT_VERSION, PROMPTS
from visual_asset_intelligence.schemas.visual_metadata import VisualMetadata


def make_report():
    samples = []
    rows = []
    for i, label in enumerate(SCENE_LABELS):
        asset_id = f"{i:064x}"
        filename = f"sample_{i}.jpg"
        samples.append(
            {
                "asset_id": asset_id,
                "filename": filename,
                "reference_scene_label": label,
                "scene_label_source": "cadb_match",
            }
        )

        def response(text, tokens=4):
            return {
                "provenance": {
                    "task": "vision",
                    "provider": "smolvlm",
                    "model": MODEL_500_ID,
                    "kind": "local",
                },
                "text": text,
                "usage": {"output_tokens": tokens},
                "elapsed_ms": 1.0,
            }

        metadata = VisualMetadata(
            asset_id=asset_id,
            model_revision=MODEL_500_REVISION,
            caption="A tree is visible.",
            scene_label="plant",
            scene_status="accepted",
            objects=("tree",),
            objects_status="accepted",
            caption_response=response("A tree is visible.", 64),
            scene_response=response("plant"),
            objects_response=response("tree"),
        )
        rows.append(
            {
                "filename": filename,
                "reference_scene_label": label,
                "scene_label_source": "cadb_match",
                "metadata": metadata.model_dump(mode="json"),
            }
        )
    manifest = {
        "split": "test",
        "manifest_sha256": "a" * 64,
        "samples": samples,
    }
    report = {
        "status": "passed",
        "split": "test",
        "manifest_sha256": manifest["manifest_sha256"],
        "heldout_manifest_sha256": None,
        "heldout_content_excluded": 0,
        "model": MODEL_500_ID,
        "model_revision": MODEL_500_REVISION,
        "prompt_version": PROMPT_VERSION,
        "prompts": PROMPTS,
        "device": "cpu",
        "dtype": "float32",
        "processor_longest_edge": IMAGE_EDGE,
        "seed": 42,
        "per_scene": 1,
        "threads": 4,
        "torch_version": "test-version",
        "transformers_version": "test-version",
        "expected_images": len(rows),
        "summary": {"completed_images": len(rows)},
        "records": rows,
    }
    return report, manifest


class MetadataPersistenceTests(unittest.TestCase):
    def test_complete_report(self):
        report, manifest = make_report()
        batch = validate_report(report, manifest)
        self.assertEqual(len(batch.records), 10)
        self.assertEqual(batch.context["manifest_sha256"], manifest["manifest_sha256"])
        self.assertNotIn("reference_scene_label", batch.records[0].model_dump())
        self.assertNotIn("reference_scene_label", batch.context)
        # The first image's reference is animal, but generated evidence is plant.
        self.assertEqual(batch.records[0].scene_label, "plant")
        self.assertEqual(caption_budget_status(batch.records[0]), "limit_reached")

    def test_reject_incomplete_report(self):
        report, manifest = make_report()
        report["status"] = "incomplete"
        with self.assertRaises(ValueError):
            validate_report(report, manifest)

    def test_reject_partial_rows(self):
        report, manifest = make_report()
        report["records"].pop()
        with self.assertRaises(ValueError):
            validate_report(report, manifest)

    def test_reject_wrong_manifest(self):
        report, manifest = make_report()
        report["manifest_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            validate_report(report, manifest)

    def test_reject_validation_split(self):
        report, manifest = make_report()
        report["split"] = "validation"
        with self.assertRaises(ValueError):
            validate_report(report, manifest)

    def test_reject_wrong_revision_prompts_and_order(self):
        for field, value in (
            ("model_revision", "0" * 40),
            ("prompts", {"caption": "different prompt"}),
            ("dtype", "float16"),
        ):
            with self.subTest(field=field):
                report, manifest = make_report()
                report[field] = value
                with self.assertRaises(ValueError):
                    validate_report(report, manifest)
        report, manifest = make_report()
        report["records"].reverse()
        with self.assertRaises(ValueError):
            validate_report(report, manifest)

    def test_reject_false_provider_and_tampered_caption(self):
        report, manifest = make_report()
        metadata = report["records"][0]["metadata"]
        for key in ("caption_response", "scene_response", "objects_response"):
            metadata[key]["provenance"]["provider"] = "other"
        with self.assertRaises(ValueError):
            validate_report(report, manifest)
        report, manifest = make_report()
        report["records"][0]["metadata"]["caption"] = "Made-up replacement."
        with self.assertRaises(ValueError):
            validate_report(report, manifest)

    def test_token_budget_unknown_and_below(self):
        for tokens, expected in (
            (None, "unknown"),
            (63, "below_limit"),
            (64, "limit_reached"),
        ):
            with self.subTest(tokens=tokens):
                report, manifest = make_report()
                report["records"][0]["metadata"]["caption_response"]["usage"][
                    "output_tokens"
                ] = tokens
                batch = validate_report(report, manifest)
                self.assertEqual(caption_budget_status(batch.records[0]), expected)

    def test_evidence_comparison_ignores_only_elapsed_times(self):
        report, _ = make_report()
        original = report["records"][0]["metadata"]
        changed = copy.deepcopy(original)
        changed["caption_response"]["elapsed_ms"] = 9999
        self.assertEqual(evidence_identity(original), evidence_identity(changed))
        changed["caption_response"]["usage"]["output_tokens"] = 2
        self.assertNotEqual(evidence_identity(original), evidence_identity(changed))


if __name__ == "__main__":
    unittest.main()
