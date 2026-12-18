"""Static catalog, trusted handler binding and strict per-tool validation."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from pydantic import JsonValue, TypeAdapter, ValidationError

from visual_asset_intelligence.agent.errors import (
    ToolArgumentsError,
    ToolExecutionError,
    ToolResultError,
    ToolUnavailableError,
)
from visual_asset_intelligence.schemas.agent_tools import (
    AssetArgs,
    ImageSearchArgs,
    RecommendImagesArgs,
    ToolCall,
    ToolName,
    ToolResult,
    VisualMetadataArgs,
    VisualSimilarityArgs,
)
from visual_asset_intelligence.schemas.catalog_query import CatalogQuery
from visual_asset_intelligence.schemas.structured_generation import (
    StrictStructuredModel,
)

MAX_TOOL_RESULT_BYTES = 64 * 1024
_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])
ToolHandler = Callable[[StrictStructuredModel], dict[str, JsonValue]]


@dataclass(frozen=True)
class ToolSpec:
    """Static trusted definition, never created from model output."""

    name: ToolName
    description: str
    arguments_model: type[StrictStructuredModel]


_SPECS = (
    ToolSpec(
        "image_search",
        "Find images by a text description using semantic retrieval.",
        ImageSearchArgs,
    ),
    ToolSpec(
        "visual_similarity",
        "Find visually similar images to a known indexed asset ID.",
        VisualSimilarityArgs,
    ),
    ToolSpec(
        "asset_details",
        "Read catalog metadata for one known asset ID; not a search.",
        AssetArgs,
    ),
    ToolSpec(
        "aesthetic_results",
        "Read stored specialist aesthetic predictions for one known asset ID.",
        AssetArgs,
    ),
    ToolSpec(
        "visual_metadata",
        "Read bounded generated visual observations for one known asset ID.",
        VisualMetadataArgs,
    ),
    ToolSpec(
        "recommend_images",
        "Rank images for a text query and optional target scene.",
        RecommendImagesArgs,
    ),
    ToolSpec(
        "catalog_query",
        "Read catalog counts, statistics, rankings or metadata coverage.",
        CatalogQuery,
    ),
)
TOOL_CATALOG: Mapping[ToolName, ToolSpec] = MappingProxyType(
    {spec.name: spec for spec in _SPECS}
)


def validate_tool_call(call: ToolCall | dict) -> tuple[ToolSpec, StrictStructuredModel]:
    """Resolve an allowlisted tool and validate its exact argument schema."""
    try:
        # Revalidate instances too: a frozen model is not a deep freeze.
        proposal = ToolCall.model_validate(
            call.model_dump(mode="python") if isinstance(call, ToolCall) else call,
            strict=True,
        )
        spec = TOOL_CATALOG[proposal.name]
        payload = spec.arguments_model.model_validate(proposal.arguments, strict=True)
        return spec, payload
    except (ValidationError, KeyError, TypeError, RecursionError) as exc:
        raise ToolArgumentsError("Tool name or arguments are not allowed.") from exc


class ToolRegistry:
    """Bind only trusted callbacks; never import or construct model-chosen tools.

    Each real handler must independently enforce its read-only implementation,
    authorization, resource limits and evidence projection. This registry
    validates and dispatches; it is not an OS or database sandbox.
    """

    def __init__(self, handlers: Mapping[str, ToolHandler] | None = None):
        bound = dict(handlers) if handlers is not None else {}
        for name, handler in bound.items():
            if name not in TOOL_CATALOG or not callable(handler):
                raise ValueError("Invalid trusted tool binding.")
        self._handlers = MappingProxyType(bound)

    @property
    def available_names(self) -> tuple[ToolName, ...]:
        """Stable catalog order; unconfigured tools are not executable."""
        return tuple(name for name in TOOL_CATALOG if name in self._handlers)

    def describe(self, *, available_only: bool = True) -> list[dict]:
        """Return descriptions and JSON schemas, never callbacks or settings."""
        names = self.available_names if available_only else tuple(TOOL_CATALOG)
        return [
            {
                "name": name,
                "description": TOOL_CATALOG[name].description,
                "available": name in self._handlers,
                "arguments_schema": (
                    TOOL_CATALOG[name].arguments_model.model_json_schema()
                ),
            }
            for name in names
        ]

    def validate(self, call: ToolCall | dict) -> tuple[ToolSpec, StrictStructuredModel]:
        """Reject invalid or unavailable calls without invoking any handler."""
        spec, payload = validate_tool_call(call)
        if spec.name not in self._handlers:
            raise ToolUnavailableError("The requested tool is not configured.")
        return spec, payload

    def execute(self, call: ToolCall | dict) -> ToolResult:
        """Execute one validated tool; never retry or choose another silently."""
        spec, payload = self.validate(call)
        try:
            raw = self._handlers[spec.name](payload)
        except Exception as exc:
            raise ToolExecutionError("Tool execution failed.") from exc

        try:
            if not isinstance(raw, dict):
                raise ValueError("Tool output must be a JSON object.")
            obj = _JSON_OBJECT.validate_python(raw, strict=True)
            encoded = json.dumps(
                obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode("utf-8")
            if len(encoded) > MAX_TOOL_RESULT_BYTES:
                raise ValueError("Tool output exceeds the evidence size limit.")
            # Detach the returned evidence from mutable handler-owned data.
            return ToolResult(name=spec.name, data=json.loads(encoded))
        except (ValidationError, ValueError, TypeError, RecursionError) as exc:
            raise ToolResultError(
                "Tool returned invalid or oversized evidence."
            ) from exc
