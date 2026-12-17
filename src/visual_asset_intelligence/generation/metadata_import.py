"""Validate complete VLM reports before persisting generated observations."""

from dataclasses import dataclass

from visual_asset_intelligence.generation.smolvlm import (
    IMAGE_EDGE,
    MODEL_REVISIONS,
    PROVIDER_NAME,
)
from visual_asset_intelligence.generation.visual_metadata import (
    PROMPT_VERSION,
    PROMPTS,
    select_scene_samples,
)
from visual_asset_intelligence.schemas.visual_metadata import VisualMetadata

CAPTION_TOKEN_BUDGET = 64


@dataclass(frozen=True)
class MetadataBatch:
    """Validated predictions and the source context, without reference labels."""

    records: tuple[VisualMetadata, ...]
    context: dict


def validate_prediction(metadata: VisualMetadata) -> None:
    """Accept only the explicitly pinned real local VLM protocol."""
    provenance = metadata.caption_response.provenance
    if (
        provenance.kind != "local"
        or provenance.provider != PROVIDER_NAME
        or MODEL_REVISIONS.get(provenance.model) != metadata.model_revision
        or metadata.schema_version != "1.1"
        or metadata.prompt_version != PROMPT_VERSION
    ):
        raise ValueError("Unsupported visual metadata provenance or protocol.")


def caption_budget_status(metadata: VisualMetadata) -> str:
    """A budget warning, not a semantic completeness or accuracy judgment."""
    tokens = metadata.caption_response.usage.output_tokens
    if tokens is None:
        return "unknown"
    if tokens >= CAPTION_TOKEN_BUDGET:
        return "limit_reached"
    return "below_limit"


def evidence_identity(payload: dict) -> dict:
    """Ignore measured response times when comparing repeated observations."""
    return {
        key: (
            {k: v for k, v in value.items() if k != "elapsed_ms"}
            if key in {"caption_response", "scene_response", "objects_response"}
            else value
        )
        for key, value in payload.items()
    }


def validate_report(report: dict, manifest: dict) -> MetadataBatch:
    """Validate the v2 test-pilot selection against an already verified manifest."""
    if report.get("status") != "passed":
        raise ValueError("Only completed metadata reports can be imported.")
    if manifest["split"] != "test" or report.get("split") != "test":
        raise ValueError("This import path requires a test manifest and report.")
    if report.get("manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("Report manifest fingerprint mismatch.")
    if (
        report.get("heldout_manifest_sha256") is not None
        or report.get("heldout_content_excluded") != 0
    ):
        raise ValueError("Unexpected held-out exclusion for the test pilot.")
    model = report.get("model")
    if (
        model not in MODEL_REVISIONS
        or report.get("model_revision") != MODEL_REVISIONS[model]
        or report.get("prompt_version") != PROMPT_VERSION
        or report.get("prompts") != PROMPTS
        or report.get("device") != "cpu"
        or report.get("dtype") != "float32"
        or report.get("processor_longest_edge") != IMAGE_EDGE
    ):
        raise ValueError("Report model, revision, or generation protocol mismatch.")
    per_scene = report.get("per_scene")
    seed = report.get("seed")
    threads = report.get("threads")
    if (
        type(per_scene) is not int
        or not 1 <= per_scene <= 5
        or type(seed) is not int
        or type(threads) is not int
        or not 1 <= threads <= 8
    ):
        raise ValueError("Invalid selection or execution parameters.")
    samples = select_scene_samples(manifest, per_scene, seed)
    rows = report.get("records")
    if (
        not isinstance(rows, list)
        or report.get("expected_images") != len(samples)
        or len(rows) != len(samples)
        or report.get("summary", {}).get("completed_images") != len(samples)
    ):
        raise ValueError("Report does not cover the complete selected sample.")
    context = {
        key: report[key]
        for key in (
            "manifest_sha256",
            "split",
            "seed",
            "per_scene",
            "threads",
            "device",
            "dtype",
            "processor_longest_edge",
            "torch_version",
            "transformers_version",
            "prompts",
        )
    }
    for key in ("torch_version", "transformers_version"):
        if not isinstance(context[key], str) or not context[key].strip():
            raise ValueError(f"Invalid runtime version: {key}")
    records = []
    for sample, row in zip(samples, rows, strict=True):
        metadata = VisualMetadata.model_validate(row["metadata"])
        validate_prediction(metadata)
        if (
            metadata.asset_id != sample["asset_id"]
            or row.get("filename") != sample["filename"]
            or metadata.caption_response.provenance.model != model
            or metadata.model_revision != report["model_revision"]
        ):
            raise ValueError("Report asset order, filename, or model mismatch.")
        records.append(metadata)
    return MetadataBatch(tuple(records), context)
