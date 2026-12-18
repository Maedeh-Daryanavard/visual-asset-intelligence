"""Plan bounded catalog actions before the existing image-intent router."""

import re
from collections.abc import Callable
from typing import get_args

from pydantic import ValidationError

from visual_asset_intelligence.agent.catalog_questions import plan_catalog_question
from visual_asset_intelligence.agent.errors import (
    ToolArgumentsError,
    ToolUnavailableError,
)
from visual_asset_intelligence.agent.tool_registry import ToolRegistry
from visual_asset_intelligence.generation.errors import GenerationError
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.schemas.agent_orchestration import (
    AgentPlan,
    AgentRequest,
)
from visual_asset_intelligence.schemas.agent_tools import SceneLabel, ToolCall
from visual_asset_intelligence.schemas.catalog_query import (
    CatalogIntentDecision,
    CatalogQuery,
)
from visual_asset_intelligence.schemas.generation import (
    ChatMessage,
    GenerationOptions,
    TextGenerationRequest,
)

_PREFIX = re.compile(r"^catalog\s*:\s*", re.I)
_RAW_SQL = re.compile(
    r"^\s*(?:select|insert|update|delete|drop|alter|truncate|grant|revoke|"
    r"create|copy|call|execute|explain)\b"
    r"|\b(?:raw sql|sql query|information_schema|pg_catalog|drop table)\b",
    re.I,
)
_CATALOG_HINT = re.compile(
    r"^\s*(?:(?:do not|don't|never)\s+)?(?:how many\b|count\b|"
    r"(?:(?:what is|give me|tell me|show me)\s+(?:the\s+)?)?"
    r"(?:number of|total number|total (?:images|assets|photos|pictures|"
    r"photographs)))"
    r"|\b(?:scene distribution|aesthetic summary|metadata coverage|"
    r"(?:average|mean) aesthetic score|"
    r"top \d+.{0,60}by aesthetic score)\b",
    re.I,
)
_SCENES = "|".join(re.escape(label) for label in get_args(SceneLabel))
_IMAGES = r"(?:images|assets|photos|pictures|photographs)"
# A second finite grammar for explicit catalog-mode LLM proposals.
# Query slots are always extracted from the original question, not the model.
_PARAPHRASES = (
    (
        "asset_count",
        rf"(?:give|tell) me the (?:total )?number of (?:registered|stored) {_IMAGES}",
    ),
    (
        "scene_count",
        rf"(?:give|tell) me the number of (?P<scene>{_SCENES}) {_IMAGES}",
    ),
    (
        "scene_distribution",
        rf"(?:give|show) me a breakdown of {_IMAGES} by scene",
    ),
    (
        "aesthetic_summary",
        rf"(?:report|calculate) the mean aesthetic score"
        rf"(?: for (?P<scene>{_SCENES}) {_IMAGES})?",
    ),
    (
        "top_aesthetic",
        rf"list the (?P<limit>[0-9]{{1,2}}) highest scoring "
        rf"(?:(?P<scene>{_SCENES}) )?{_IMAGES} by aesthetics",
    ),
    (
        "visual_metadata_coverage",
        rf"tell me how many {_IMAGES} have generated visual observations",
    ),
)
CATALOG_INTENT_PROMPT = (
    "Classify one read-only image database question. Choose exactly one operation: "
    "asset_count (total images); scene_count (number for one scene); "
    "scene_distribution (counts grouped by scene); aesthetic_summary "
    "(mean/min/max aesthetic score); top_aesthetic (highest scoring images); "
    "visual_metadata_coverage (number of images with generated descriptions); "
    "clarify (unrecognized or unsupported). "
    "Output only a JSON object with the key operation. Do not output SQL, "
    "scene labels, limits, explanations or other fields."
)


class LLMCatalogClassifier:
    """Ask the existing typed generator for an operation label only."""

    def __init__(self, generation: GenerationService):
        self._generation = generation

    def __call__(self, question: str) -> CatalogIntentDecision:
        request = TextGenerationRequest(
            messages=(
                ChatMessage(role="system", content=CATALOG_INTENT_PROMPT),
                ChatMessage(role="user", content=question),
            ),
            options=GenerationOptions(
                output_format="json", max_output_tokens=48, temperature=0
            ),
        )
        return self._generation.generate_typed_text(
            request, CatalogIntentDecision, allow_single_json_fence=True
        ).payload


def _question(message: str) -> str:
    return _PREFIX.sub("", message, count=1)


def _paraphrase(message: str) -> CatalogQuery | None:
    if _PREFIX.match(message) is None:
        return None
    text = " ".join(_question(message).casefold().split()).removesuffix("?")
    for operation, pattern in _PARAPHRASES:
        match = re.fullmatch(pattern, text)
        if match is None:
            continue
        fields = {k: v for k, v in match.groupdict().items() if v is not None}
        if "limit" in fields:
            limit = int(fields["limit"])
            if not 1 <= limit <= 10:
                return None
            fields["limit"] = limit
        return CatalogQuery(operation=operation, **fields)
    return None


def catalog_route(message: str) -> bool:
    """Recognize catalog-shaped input, even when it must be rejected."""
    return bool(
        _PREFIX.match(message)
        or _RAW_SQL.search(message)
        or _CATALOG_HINT.search(message)
        or plan_catalog_question(message)
    )


def catalog_needs_model(message: str) -> bool:
    return (
        plan_catalog_question(_question(message)) is None
        and _paraphrase(message) is not None
    )


def _conflicting_context(request: AgentRequest, query: CatalogQuery) -> bool:
    # Do not silently use an unrelated selected asset, scene, or result count.
    return (
        request.asset_id is not None
        or (request.target_scene is not None and request.target_scene != query.scene)
        or (
            request.top_k is not None
            and (
                query.operation != "top_aesthetic"
                or request.top_k != query.effective_limit
            )
        )
    )


def plan_catalog_request(
    request: AgentRequest,
    registry: ToolRegistry,
    classifier: Callable[[str], CatalogIntentDecision] | None = None,
) -> AgentPlan | None:
    """Return a guarded catalog plan, or None to continue ordinary image routing."""
    message = request.message
    if not catalog_route(message):
        return None

    if _RAW_SQL.search(_question(message)):
        return AgentPlan(
            status="unsupported",
            source="policy",
            reason="Raw SQL and database commands are not supported.",
        )

    query = plan_catalog_question(_question(message))
    source = "explicit_rule"
    info = {"rule_intent": "catalog_query"} if query is not None else {}
    if query is None:
        candidate = _paraphrase(message)
        if candidate is None or classifier is None:
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="Use one supported catalog count, summary or ranking question.",
            )
        if _conflicting_context(request, candidate):
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="Clear conflicting asset, scene or result-count context.",
            )
        try:
            proposal = classifier(_question(message))
            if not isinstance(proposal, CatalogIntentDecision):
                raise TypeError("Invalid catalog proposal.")
            proposal = CatalogIntentDecision.model_validate(
                proposal.model_dump(), strict=True
            )
        except (GenerationError, ValidationError, TypeError):
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="The model did not provide a valid catalog operation.",
                model_failed=True,
            )
        if proposal.operation != candidate.operation:
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="The model proposal does not match the supported question.",
                model_intent="catalog_query",
            )
        query = candidate
        source = "llm_proposal"
        info = {"model_intent": "catalog_query"}

    if _conflicting_context(request, query):
        return AgentPlan(
            status="clarify",
            source="policy",
            reason="Clear conflicting asset, scene or result-count context.",
            **info,
        )
    call = ToolCall(name="catalog_query", arguments=query.model_dump(exclude_none=True))
    try:
        registry.validate(call)
    except ToolUnavailableError:
        return AgentPlan(
            status="unavailable",
            source=source,
            reason="Catalog query is not configured.",
            **info,
        )
    except ToolArgumentsError:
        return AgentPlan(
            status="clarify",
            source="policy",
            reason="The proposed query arguments are not allowed.",
            **info,
        )
    return AgentPlan(
        status="ready_for_confirmation",
        source=source,
        reason="Review the read-only catalog operation and filters before execution.",
        tool_call=call,
        **info,
    )
