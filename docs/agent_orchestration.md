# Controlled assistant intent planning

The local Qwen 0.5B pilot showed that format conformance and factual correctness
are different problems. Typed generation accepted all eight regression/held-out
objects, but only seven had the expected values. In particular, an asset-details
request was misclassified as image search. Do not rely on LLM output alone for
tool dispatch.

## Policy

- The model receives the user message and proposes only one enumerated intent.
- The bounded English pilot rules prioritize explicit operations over conflicting
  model proposals. These are conservative heuristics, not complete intent
  recognition, syntactic security checks, or an authorization system.
- Arguments come from the original message or explicit caller-supplied context:
  selected asset ID, result count and optional target scene. A syntactically valid
  asset ID is not a guarantee of existence or authorization.
- Conflicting identifiers, multiple recognized specialized intents, recognized
  negated actions, missing required identifiers and invalid recognized counts
  produce clarification. Recognized mutation requests are unsupported. Unknown
  intents can require clarification. The regexes do not recognize every possible
  unsafe, negated, ambiguous or non-English request.
- Registry validation checks exact typed arguments and whether a handler is bound.
  The planner never executes a handler. A ready plan is a proposal, not authority.
- The run method generates a fresh plan itself. A trusted in-process caller may
  confirm that exact plan via a callback returning literal True. Changed plans,
  failed confirmations and non-ready plans cannot dispatch. There is no
  client-supplied execution plan, persistent approval token or HTTP route here.
- At most one read-oriented registered handler can run. No retries, arbitrary
  SQL, shells, dynamic tool names, response synthesis or multi-step agent loops.
  A production handler still needs authorization, independent resource limits,
  read-only implementation and bounded evidence.

## Engineering validation

The evaluate_agent_routing script compares the raw intent proposal to the guarded
plan using 12 hand-authored regression cases. Nine cases request classification,
and early policy stops the remaining cases. It reports exact plans including
arguments and separately counts accepted and correct model proposals.
The offline mode deliberately predicts image_search for every classification.
The live mode uses the cached pinned Qwen model. Neither runs any image tool,
touches the database or requires a server. Fake handler bindings only make the
catalog available for plan validation. Small-case results are not representative
accuracy estimates. The model-only implicit request can remain incorrect in the
live pilot, because confirmation is required even for a valid-looking plan.

The in-process planner described above is now reused by the
[confirmation-based HTTP API](assistant_api.md). The original image routing
benchmark remains unchanged. [Catalog reasoning](catalog_queries.md) adds a
separate direct-question grammar, optional typed operation proposal with
independent agreement checks, and a seventh read-only tool. No proposal can
execute arbitrary SQL.
