# Local LLM and controlled assistant validation

Scope: issues #71 and #72. These engineering checks were run locally on
Windows using Python 3.12.2, CPU PyTorch 2.15.0, Transformers 4.57.6,
four threads for model pilots, and approximately 16 GB total RAM.
No CUDA or cloud inference was used. Reports containing per-case evidence
remain in the ignored outputs directory.

## Model and typed generation

- Model: Qwen/Qwen2.5-0.5B-Instruct.
- Pinned revision: c89bee90d9f811437d9735454613c35b4a3c4dc8.
- Device and dtype: CPU, float32.
- Original cached pilot: 19.19 seconds total, 3124.6 MiB sampled peak
  process RSS, zero of four JSON cases accepted by the strict parser.

The raw-output diagnostic showed that the original JSON responses were
actually correct objects inside complete Markdown fences. A few-shot prompt
produced bare objects but introduced semantic errors. The implemented typed
path retains the original prompt protocol, optionally accepts a single
complete JSON fence, and uses strict task-specific schema validation.
It neither repairs values nor executes arbitrary generated text.

| Engineering check | Cases | Format/schema accepted | Exact values |
|---|---:|---:|---:|
| Original JSON, strict parser | 4 | 0 | 0 |
| Original JSON, diagnostic single-fence envelope | 4 | 4 | 4 |
| Few-shot bare JSON, diagnostic | 4 | 4 | 2 |
| Typed regression prompts | 4 | 4 | 4 |
| Typed new prompts | 4 | 4 | 3 |

The typed run sampled 2822.0 MiB peak process RSS. The new intent case
was schema-valid but selected the wrong intent. Both diagnostic text-summary
variants added unsupported totals. Structured format acceptance therefore
does not establish factual or semantic accuracy.

## Tool routing and live evidence

| Routing check | Raw proposals exact | Guarded plans exact |
|---|---:|---:|
| Synthetic offline classifier | 3/9 | 12/12 |
| Real Qwen classifier | 3/9 | 11/12 |

The synthetic classifier was deliberately incorrect on several cases.
The guarded router prioritizes explicit rules, validates arguments and
clarifies missing or ambiguous inputs; it is not an unrestricted agent.
In the real run an implicit retrieval request produced an incorrect visual
similarity intent with no asset ID. The planner safely requested clarification.
Neither routing check executed any tools. These small hand-authored
test sets are exploratory, not estimates of population-level accuracy.

The live-tool smoke passed for all six tools against the isolated 872-image
evaluation catalog: semantic search, visual similarity, asset details,
stored aesthetic results, generated metadata and recommendations.
It checked actual database identity, read-only transactions, existing
vector inventories and unchanged database counts and asset/version
inventories after execution. These are bounded integrity checks, not a
bitwise database audit. CLIP text encoding was validated from cached
configuration and weight snapshots in offline mode.

## HTTP validation

The local FastAPI run passed configuration/provenance checks, invalid-input
handling, cancellation, preview, explicit confirmation, successful execution
and replay protection for all six live tools. The focused test command
reported 96 passed tests and 109 passed subtests, with one pre-existing
Starlette test-client deprecation warning.

The Qwen fallback smoke reported attempted=true, model_failed=true,
model_intent=null, plan_status=clarify and tool_executed=false.
This demonstrates safe failure handling, not successful HTTP model inference.
Available RAM before startup was approximately 4.1 GiB, below the 4.5 GiB
routing guard; insufficient memory is a plausible explanation, but the
public failure result alone does not establish its exact cause. Standalone
Qwen inference was successfully measured earlier. Do not reduce the guard
merely to obtain a successful smoke result.

## Reproduction

Run from the repository root in an environment with the existing vision
dependencies and pinned cached models. Use the evaluation catalog for
live tests and the configured HF_HOME/HF_HUB_CACHE on the model drive.
The following commands do not request new model downloads:

```powershell
python -m scripts.pilot_qwen --threads 4 --output outputs/evaluation/llm/pilot_qwen_cached.json
python -m scripts.diagnose_qwen_outputs --threads 4 --output outputs/evaluation/llm/qwen_output_diagnostics.json
python -m scripts.evaluate_typed_llm --threads 4 --output outputs/evaluation/llm/typed_evaluation.json
python -m scripts.evaluate_agent_routing --offline --output outputs/evaluation/llm/agent_routing_offline.json
python -m scripts.evaluate_agent_routing --threads 4 --output outputs/evaluation/llm/agent_routing_qwen.json
```

See [live tools](agent_live_tools.md) and [assistant API](assistant_api.md)
for catalog requirements and runtime settings. Actual hardware, available
memory and dependency versions affect runtime. The live smoke scripts must
use the verified evaluation database and existing evaluation vector store,
not the main application catalog.

## Release scope and remaining work

- Bounded read-only database reasoning is now implemented and validated
  separately; see [catalog queries](catalog_queries.md) for Issue #73 results.
- Document source search and the conversational dashboard are implemented.
  Extractive QA stays experimental because measured answer coverage is low.
  See [Phase 3 evaluation](evaluation/phase3_results.md).
- Successful real HTTP fallback inference under adequate RAM, wider
  independently annotated evaluation and stronger factual answering remain
  future work. The rules-only local release does not rely on successful
  HTTP LLM inference.

The assistant is a local single-user development API, not an authenticated
multi-user service. Tool plans require explicit confirmation; outputs are
evidence rather than authoritative facts. Unreviewed generated observations
and specialist aesthetic predictions retain their provenance and limitations.
