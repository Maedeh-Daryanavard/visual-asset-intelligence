"""Structured, auditable VLM predictions, separate from reference annotations."""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from visual_asset_intelligence.datasets.aadb import SCENE_LABELS
from visual_asset_intelligence.schemas.generation import GenerationResponse

AssetId = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
SceneLabel = Literal[
    "animal",
    "architecture",
    "cityscape",
    "human",
    "indoor",
    "landscape",
    "night",
    "other",
    "plant",
    "static",
]
FieldStatus = Literal["accepted", "unknown", "unparsed"]
ObjectTerm = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)
]


UNKNOWN = {"unknown", "none", "not sure", "uncertain", "n/a"}
OBJECT_PATTERN = re.compile(r"[a-z0-9]+(?:[ '\-][a-z0-9]+)*", re.IGNORECASE)


def parse_scene(text: str):
    """Accept an exact vocabulary label or mark the response unparsed."""
    value = text.strip().casefold().removesuffix(".").strip()
    if value.startswith("scene:"):
        value = value.removeprefix("scene:").strip()
    if value in SCENE_LABELS:
        return value, "accepted"
    if value in UNKNOWN:
        return None, "unknown"
    return None, "unparsed"


def parse_objects_v1(text: str):
    """Accept only short comma-delimited terms; never infer missing objects."""
    value = text.strip().casefold().removesuffix(".").strip()
    if value.startswith("objects:"):
        value = value.removeprefix("objects:").strip()
    if value in UNKNOWN:
        return (), "unknown"
    terms = [term.strip() for term in value.split(",")]
    if not 1 <= len(terms) <= 5:
        return (), "unparsed"

    cleaned = []
    for term in terms:
        # The last list item sometimes begins with the conjunction "and".
        term = term.removeprefix("and ").strip()
        if (
            not OBJECT_PATTERN.fullmatch(term)
            or len(term) > 80
            or len(term.split()) > 5
            or term in UNKNOWN
            or term.startswith(("there ", "this ", "it ", "the image "))
        ):
            return (), "unparsed"
        if term not in cleaned:
            cleaned.append(term)
    return tuple(cleaned), "accepted"


# Conservative lexical screen only, not a grammatical or truth verifier.
FINITE_VERBS = frozenset(
    {
        "is",
        "are",
        "am",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "does",
        "do",
        "did",
        "can",
        "could",
        "will",
        "would",
        "should",
        "must",
        "seems",
        "looks",
    }
)
ARTICLES = frozenset({"a", "an", "the", "and"})


def parse_objects(text: str):
    """Reject obvious sentence-like responses while preserving uncertainty."""
    terms, status = parse_objects_v1(text)
    if status != "accepted":
        return terms, status
    for term in terms:
        words = set(term.split())
        if words & FINITE_VERBS or not words - ARTICLES:
            return (), "unparsed"
        if term.startswith(("there ", "this ", "it ", "the image ")):
            return (), "unparsed"
    return terms, status


class VisualMetadata(BaseModel):
    """Machine-generated observations; accepted means format, not factual truth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: AssetId
    schema_version: Literal["1.0", "1.1"] = "1.1"
    prompt_version: Literal["smolvlm-metadata-v1", "smolvlm-metadata-v2"] = (
        "smolvlm-metadata-v2"
    )
    model_revision: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]
    caption: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
    ]
    scene_label: SceneLabel | None = None
    scene_status: FieldStatus
    objects: tuple[ObjectTerm, ...] = Field(default=(), max_length=5)
    objects_status: FieldStatus
    caption_response: GenerationResponse
    scene_response: GenerationResponse
    objects_response: GenerationResponse

    @model_validator(mode="after")
    def validate_evidence(self):
        if self.caption != self.caption_response.text.strip():
            raise ValueError("Caption must match the generated evidence.")
        if (self.scene_status == "accepted") != (self.scene_label is not None):
            raise ValueError("Scene status and scene label disagree.")
        if (self.objects_status == "accepted") != bool(self.objects):
            raise ValueError("Objects status and objects disagree.")
        if len(set(term.casefold() for term in self.objects)) != len(self.objects):
            raise ValueError("Object terms must be unique.")
        if parse_scene(self.scene_response.text) != (
            self.scene_label,
            self.scene_status,
        ):
            raise ValueError("Scene label must match the parsed model evidence.")
        object_parser = (
            parse_objects_v1 if self.schema_version == "1.0" else parse_objects
        )
        if object_parser(self.objects_response.text) != (
            self.objects,
            self.objects_status,
        ):
            raise ValueError("Objects must match the parsed model evidence.")
        provenances = [
            self.caption_response.provenance,
            self.scene_response.provenance,
            self.objects_response.provenance,
        ]
        if any(p.kind == "mock" or p.task != "vision" for p in provenances):
            raise ValueError("Metadata requires real vision-provider provenance.")
        if any(p != provenances[0] for p in provenances[1:]):
            raise ValueError("Metadata fields must come from the same provider/model.")
        return self
