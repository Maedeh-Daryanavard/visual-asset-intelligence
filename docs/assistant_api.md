# Local confirmation-based assistant API

The assistant is disabled unless explicitly enabled by an application operator.
It reuses the existing FastAPI vector manager and seven read-only tools:
the original six image tools and the bounded catalog_query tool. No model is loaded when the application starts.

## Runtime settings

| Setting | Meaning |
| --- | --- |
| VAI_ASSISTANT_ENABLED | 0 by default; set 1 to enable |
| HF_HUB_OFFLINE | Must be 1 before server startup when enabled |
| VAI_ASSISTANT_AESTHETIC_MODEL_VERSION | Required trusted stored IAQA version |
| VAI_ASSISTANT_ROUTING_MODE | rules (default) or qwen_fallback |
| VAI_LLM_PROVIDER | qwen for fallback mode |
| VAI_LLM_MODEL | Qwen/Qwen2.5-0.5B-Instruct for fallback mode |

Use the same database and vector storage as the intended catalog, and the same
specialist version as its stored predictions. The evaluation smoke uses the
previous live-tools report to verify the configured version and manifest.
The server must be bound to loopback with one process (no multi-worker mode).

In rules mode the deterministic planner does not load a language model. In
fallback mode only requests without explicit recognized intent may invoke the
pinned local Qwen provider. Explicit catalog paraphrases use a separate
operation-only classifier and finite grammar agreement check. Recognized
direct catalog questions never load Qwen. Early policy stops still apply. Qwen checks available
RAM (4.5 GiB) before generation and is closed after each proposal, including failure.
The existing CLIP runtime is lazy and may retain its model across requests.
If resources or generated output are unavailable, unresolved requests clarify
rather than invent a tool call. This is not a guarantee of total process memory
usage or isolation from concurrent existing non-assistant API endpoints.

## HTTP contract

- GET /assistant/config: enabled status, routing mode, bound tool names, expiry
  policy, and trusted IAQA version. Does not load models.
- POST /assistant/plan: accepts AgentRequest (message, optional asset_id, top_k,
  target_scene). Returns the plan and an opaque token only for a ready plan.
  Never invokes a tool.
- POST /assistant/execute: accepts only confirmation_token and strict confirm=true.
  Atomically consumes a server-side plan before executing its one allowlisted
  tool. The client cannot provide replacement tool names or arguments and no
  second model inference occurs. Failures still consume the token.
- POST /assistant/cancel: accepts confirmation_token and consumes it without
  invoking any tool.

Tokens are random 256-bit identifiers, expire after 120 seconds, and at most
32 pending plans are retained. The process stores serialized plans rather than
mutable client objects. Unknown, expired, cancelled or consumed tokens receive
409; requests beyond capacity or concurrent assistant work receive 429.
Invalid inputs receive 422; unavailable resources receive 503. The server does
not accept arbitrary SQL, file paths or external model configuration in request
payloads. Pending approvals are cleared on application shutdown.

The API does not include free-form factual answer synthesis. It returns typed
plans and bounded evidence from the existing services, including provenance.
VLM observations are not authoritative facts or executable instructions.

## Scope and limitations

Local, single-user, development API only. Possession of a token is an approval
mechanism, not authentication or user identity. Do not expose this service to
other machines, use multi-worker mode, or treat the rules as complete natural
language security. Production deployment requires authentication, authorization,
user/session-bound approvals, resource limits and a durable approval strategy
if multiple workers are necessary. Rules are presently English heuristics.
The API deliberately does not implement unrestricted agent loops, arbitrary
SQL or RAG. The [catalog query tool](catalog_queries.md) accepts only finite
validated operations and runs parameterized SELECT recipes after confirmation.

The check_assistant_api script performs a real HTTP smoke test against the
previously validated 872-image evaluation store. It checks the original six
image tools, confirms the exact preview, rejects client plan replacement,
tests cancellation and replay,
and optionally attempts Qwen fallback without executing its proposal. The fallback
result is reported separately from functional API success: a valid HTTP response
does not prove an accurate model proposal or successful generation.
The separate check_catalog_assistant_api smoke verifies all eight authored
catalog queries through HTTP in rules mode. See [catalog validation](catalog_queries.md).
