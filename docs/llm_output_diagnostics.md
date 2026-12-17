# Qwen output diagnostics

The five-case Qwen2.5-0.5B CPU pilot completed with the pinned checkpoint,
and a separate cached run completed in 19.19 seconds (sampled peak process
RSS 3124.6 MiB). However, strict JSON acceptance and exact expected-object
matching were both 0/4 in both runs. The summary added an unsupported total
of 1027 items. The model was not cleared for autonomous tool selection.

A direct-provider diagnostic records raw returned text for the same fixed
synthetic prompts, comparing the original prompt protocol with a few-shot
variant. Both use the same checkpoint, token budget, temperature and CPU.
The diagnostic classifies exact JSON objects, complete single JSON fences
and other rejected outputs, distinguishing parser acceptance from exact
expected-object matching. A single fenced but valid object remains
rejected by the production parser. No general prose extraction, JSON repair,
tool invocation, SQL, database writes or user inputs are permitted here.

```powershell
python -m scripts.diagnose_qwen_outputs --threads 4 --output outputs/evaluation/llm/qwen_output_diagnostics.json
```

The command uses the cached model only. These repeated synthetic cases
provide a diagnostic, not independent evaluation. Formal tool selection
and grounding tests must use separate examples. If failures are primarily
semantic, better prompting or a stronger CPU-compatible model may be
needed, independent of validation and constrained output formatting.
