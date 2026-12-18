"""Bounded hybrid intent planning and caller-confirmed single-tool execution."""

import re
from collections.abc import Callable

from pydantic import ValidationError

from visual_asset_intelligence.agent.catalog_planning import (
    catalog_needs_model,
    catalog_route,
    plan_catalog_request,
)
from visual_asset_intelligence.agent.errors import (
    ToolArgumentsError,
    ToolError,
    ToolUnavailableError,
)
from visual_asset_intelligence.agent.tool_registry import ToolRegistry
from visual_asset_intelligence.generation.errors import GenerationError
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.schemas.agent_orchestration import (
    AgentPlan,
    AgentRequest,
    AgentRun,
    IntentDecision,
)
from visual_asset_intelligence.schemas.agent_tools import ToolCall
from visual_asset_intelligence.schemas.catalog_query import CatalogIntentDecision
from visual_asset_intelligence.schemas.generation import (
    ChatMessage,
    GenerationOptions,
    TextGenerationRequest,
)

POLICY_VERSION = "hybrid-intent-v2-catalog"
INTENT_PROMPT = (
    "Classify the user's request into exactly one intent. "
    "image_search: find pictures from a text description; "
    "visual_similarity: find pictures visually similar to an existing image; "
    "asset_details: show catalog details, filename or dimensions of an image; "
    "aesthetic_results: read stored aesthetic scores for an image; "
    "visual_metadata: read generated captions or objects for an image; "
    "recommend_images: recommend or rank images; "
    "clarify: request is ambiguous or incomplete; "
    "unsupported: unrelated or modification request. "
    "Return only a JSON object with the key intent. Never supply arguments."
)
# Conservative English pilot rules, not a complete natural-language parser.
_SPECIAL_RULES = (
    (
        "visual_similarity",
        r"\b(?:visually similar|similar images|similar photos|"
        r"similar pictures|look like)\b",
    ),
    ("aesthetic_results", r"\b(?:aesthetic|aesthetics|beauty score)\b"),
    (
        "visual_metadata",
        r"\b(?:vlm|captions?|(?:generated )?visual metadata|"
        r"generated descriptions?|visual observations)\b",
    ),
    (
        "asset_details",
        r"\b(?:details|dimensions|resolution|filename|"
        r"file size|width|height|catalog metadata)\b",
    ),
    ("recommend_images", r"\b(?:recommend|recommendations?|suggest|rank)\b"),
)
_SEARCH_VERB = re.compile(r"\b(?:find|search|retrieve|show)\b", re.I)
_IMAGE_WORD = re.compile(r"\b(?:images?|photos?|pictures?|photographs?)\b", re.I)
_ASSET_ID = re.compile(r"(?<![A-Za-z0-9_])[a-f0-9]{64}(?![A-Za-z0-9_])")
_MUTATION = re.compile(
    r"\b(?:delete|remove|drop|truncate|update|insert|modify|execute|run|upload)"
    r"\s+(?:(?:all|the|a|an)\s+)?"
    r"(?:assets?|images?|records?|tables?|sql|quer(?:y|ies)|commands?|"
    r"shell|database|files?)\b",
    re.I,
)
_NEGATED_ACTION = re.compile(
    r"\b(?:do not|don't|never)\s+"
    r"(?:find|search|recommend|suggest|show|retrieve|rank|run|execute)\b",
    re.I,
)
_COUNT = re.compile(
    r"\b(?:find|show|recommend|suggest|retrieve|return|search for)\s+"
    r"(?:me\s+)?(?:the\s+)?(\d+)\b",
    re.I,
)
_ASSET_TOOLS = {
    "asset_details",
    "aesthetic_results",
    "visual_similarity",
    "visual_metadata",
}
_COUNT_TOOLS = {
    "image_search",
    "visual_similarity",
    "visual_metadata",
    "recommend_images",
}


class AgentApprovalError(ToolError):
    """Approval could not be established for the unchanged server-side plan."""


class LLMIntentClassifier:
    """Use typed generation to obtain a proposal, not execution authority."""

    def __init__(self, generation: GenerationService):
        self._generation = generation

    def __call__(self, message: str) -> IntentDecision:
        request = TextGenerationRequest(
            messages=(
                ChatMessage(role="system", content=INTENT_PROMPT),
                ChatMessage(role="user", content=message),
            ),
            options=GenerationOptions(
                output_format="json", max_output_tokens=48, temperature=0
            ),
        )
        return self._generation.generate_typed_text(
            request, IntentDecision, allow_single_json_fence=True
        ).payload


def explicit_intents(message: str) -> tuple[str, ...]:
    if catalog_route(message):
        return () if catalog_needs_model(message) else ("catalog_query",)
    matches = tuple(
        name for name, pattern in _SPECIAL_RULES if re.search(pattern, message, re.I)
    )
    if matches:
        return matches
    if _SEARCH_VERB.search(message) and _IMAGE_WORD.search(message):
        return ("image_search",)
    return ()


def _identity(request: AgentRequest):
    ids = set(_ASSET_ID.findall(request.message))
    if request.asset_id:
        ids.add(request.asset_id)
    if len(ids) > 1:
        return None, True
    return next(iter(ids), None), False


def _count(request: AgentRequest):
    numbers = {int(value) for value in _COUNT.findall(request.message)}
    if request.top_k is not None:
        numbers.add(request.top_k)
    if len(numbers) > 1 or any(not 1 <= value <= 10 for value in numbers):
        return None
    return next(iter(numbers), 5)


class AgentOrchestrator:
    """Build a bounded read-only proposal and execute only after trusted approval."""

    def __init__(
        self,
        registry: ToolRegistry,
        classifier: Callable[[str], IntentDecision] | None = None,
        *,
        catalog_classifier: Callable[[str], CatalogIntentDecision] | None = None,
    ):
        self.registry = registry
        self.classifier = classifier
        self.catalog_classifier = catalog_classifier

    def plan(self, request: AgentRequest) -> AgentPlan:
        if not isinstance(request, AgentRequest):
            raise TypeError("AgentRequest is required.")
        # Revalidate even constructed or copied model instances.
        request = AgentRequest.model_validate(request.model_dump(), strict=True)
        message = request.message
        if _MUTATION.search(message):
            return AgentPlan(
                status="unsupported",
                source="policy",
                reason="Only read-only image tools are supported.",
            )
        if _NEGATED_ACTION.search(message):
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="Please specify one positive action.",
            )
        catalog_plan = plan_catalog_request(
            request, self.registry, self.catalog_classifier
        )
        if catalog_plan is not None:
            return catalog_plan
        rules = explicit_intents(message)
        if len(rules) > 1:
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="Please choose one of the requested image operations.",
            )
        rule = rules[0] if rules else None
        asset_id, conflict = _identity(request)
        if conflict:
            return AgentPlan(
                status="clarify",
                source="policy",
                rule_intent=rule,
                reason="Please select exactly one consistent asset ID.",
            )

        model_intent = None
        model_failed = False
        if self.classifier is not None:
            try:
                decision = self.classifier(message)
                if not isinstance(decision, IntentDecision):
                    # An invalid injected classifier has no routing authority.
                    model_failed = True
                else:
                    model_intent = IntentDecision.model_validate(
                        decision.model_dump(), strict=True
                    ).intent
            except (GenerationError, ValidationError):
                model_failed = True

        info = {
            "rule_intent": rule,
            "model_intent": model_intent,
            "model_failed": model_failed,
        }
        intent = rule or model_intent
        source = "explicit_rule" if rule else "llm_proposal"
        if intent == "catalog_query":
            # The generic image classifier cannot authorize catalog arguments.
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="Ask a supported catalog question.",
                **info,
            )
        if intent == "unsupported":
            return AgentPlan(
                status="unsupported",
                source=source,
                reason="This request is outside the configured image tools.",
                **info,
            )
        if intent is None or intent == "clarify":
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="Please specify the image operation you want.",
                **info,
            )
        if intent in _ASSET_TOOLS and asset_id is None:
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="Please select an existing image or provide its asset ID.",
                **info,
            )
        count = _count(request) if intent in _COUNT_TOOLS else 5
        if count is None:
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="Specify one result count between 1 and 10.",
                **info,
            )
        if intent in ("image_search", "recommend_images"):
            arguments = {"query": request.message, "top_k": count}
            if intent == "recommend_images" and request.target_scene is not None:
                arguments["target_scene"] = request.target_scene
        else:
            arguments = {"asset_id": asset_id}
            if intent == "visual_similarity":
                arguments["top_k"] = count
            elif intent == "visual_metadata":
                arguments["limit"] = count

        try:
            proposal = ToolCall(name=intent, arguments=arguments)
            self.registry.validate(proposal)
        except ToolUnavailableError:
            return AgentPlan(
                status="unavailable",
                source=source,
                reason="The requested image tool is not configured.",
                **info,
            )
        except (ToolArgumentsError, ValidationError):
            return AgentPlan(
                status="clarify",
                source="policy",
                reason="The proposed arguments are not allowed.",
                **info,
            )

        return AgentPlan(
            status="ready_for_confirmation",
            source=source,
            reason="Review the proposed tool and arguments before execution.",
            tool_call=proposal,
            **info,
        )

    def run(
        self,
        request: AgentRequest,
        *,
        approve: Callable[[AgentPlan], bool] | None = None,
    ) -> AgentRun:
        """Plan and optionally execute one action in the same trusted call.

        Approval is a caller-owned callback, never LLM output. This does not
        accept a client-supplied plan or provide a persistent approval token.
        """
        plan = self.plan(request)
        if plan.tool_call is None or approve is None:
            return AgentRun(plan=plan)
        before = plan.model_dump_json()
        try:
            approved = approve(plan)
        except Exception as exc:
            raise AgentApprovalError("Tool approval failed.") from exc
        if plan.model_dump_json() != before:
            raise AgentApprovalError("The plan changed during approval.")
        if approved is not True:
            return AgentRun(plan=plan)
        approved_plan = AgentPlan.model_validate_json(before, strict=True)
        return AgentRun(
            plan=approved_plan, result=self.registry.execute(approved_plan.tool_call)
        )
