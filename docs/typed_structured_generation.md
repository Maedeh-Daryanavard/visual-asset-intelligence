# Typed structured generation

## Diagnostic decision

The original Qwen2.5-0.5B pilot rejected all four JSON outputs. The raw-output
diagnostic established that all four were valid and exactly matched their
reference objects inside a complete JSON Markdown fence. The few-shot variant
produced four bare JSON objects, but matched only two expected objects: it
altered a filename and hallucinated an extra field. Neither variant produced
a factual plain-text summary (both added unsupported totals).

For the next engineering pilot we retain the original prompt protocol and
permit a complete single JSON fence only in an explicitly opted-in typed
text generation call. We do not relax existing untyped text or vision
validation. Model fluency and JSON parsing alone are insufficient to
authorize a tool or claim factual correctness.

## Contract

- A trusted caller supplies a `StrictStructuredModel` subclass, not a model-
  generated or user-supplied schema. Define all nested result schemas with
  the same strict, extra-forbidding policy.
- Request JSON mode explicitly. Validate all outputs against the declared
  schema with strict type validation and field constraints.
- Bare objects remain the default. The opt-in fence path accepts only one
  full JSON or unlabeled Markdown fence, with no surrounding prose or
  multiple outputs. Duplicate keys, arrays and non-finite numbers are
  rejected. No general extraction, repair, eval or execution.
- Preserve the original response text, provenance and token counts for
  auditing; return the validated payload and its envelope classification.
- Token limits, adapter lifecycle, cloud opt-in and concurrency checks are
  retained. There are no tools, database writes or new HTTP routes here.
- This is strict post-generation validation, not constrained decoding.
  A schema-valid object can still contain incorrect or unsupported facts;
  downstream tool authorization and evidence verification remain separate.

## CPU engineering check

```powershell
python -m scripts.evaluate_typed_llm --threads 4 --output outputs/evaluation/llm/typed_evaluation.json
```

The pinned cached model runs eight structured synthetic cases: the original
four regression prompts and four new prompts. Report schema acceptance,
exact reference-object matches, envelope count, elapsed times and sampled
peak process RSS separately for the two groups. These are small engineering
checks, not a general model-quality or security guarantee. Invalid results
are rejected rather than silently coerced or executed. Do not select a
model based solely on a syntactic success rate.
