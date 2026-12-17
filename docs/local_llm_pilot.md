# Local LLM and structured-generation pilot (issue #71)

This step adds a lazy local text adapter to the existing provider registry.
It does not execute tools, SQL, shell commands, or database writes. The
provider is disabled by default; the pilot is an explicit opt-in, using
no cloud inference or private catalog data.

## Candidate and constraints

- Model: Qwen/Qwen2.5-0.5B-Instruct
- Pinned revision: c89bee90d9f811437d9735454613c35b4a3c4dc8
- [Official checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/c89bee90d9f811437d9735454613c35b4a3c4dc8)
- CPU, float32, four threads (configurable in the CLI), cached Safetensors only.
- Only the required model and tokenizer files are downloaded (approximately
  1 GB on disk); ONNX alternatives are excluded.
- Input limit: 2048 tokens after applying the chat template.
- Pilot output limit: 64 tokens, deterministic greedy decoding.
- 4.5 GiB available RAM required to start the pilot, with a second 4.0 GiB
  check before model loading. These guards are not memory guarantees. Run
  the pilot in a separate process with the API/dashboard and other models
  stopped. Timeouts are cooperative, not hard process interruption.
- No new Python dependencies: the existing vision extra supplies the runtime.

JSON mode instructs the model to emit a single object. The generation
service applies its existing strict parser, rejecting prose, Markdown
fences, duplicate keys and non-finite numbers. Prompting is not constrained
decoding, a parsed JSON object is not proof of semantic correctness, and
an invalid result is never automatically executed.

## CPU pilot

On Windows, confirm that HF_HOME/HF_HUB_CACHE point to a drive with adequate
space before permitting the first download.

```powershell
python -m scripts.pilot_qwen --threads 4 --allow-download --output outputs/evaluation/llm/pilot_qwen.json
python -m scripts.pilot_qwen --threads 4 --output outputs/evaluation/llm/pilot_qwen_cached.json
```

The five synthetic cases cover one plain-text summary and four JSON tasks
with explicit expected objects. The report separates parser acceptance
from exact reference-object matching. The plain-text response requires
inspection. A completed run does not imply that every response is valid
or that the model is suitable for real tool selection. Review latency,
sampled peak process RSS, reply quality and token usage before proceeding.
The evaluation does not estimate broad LLM quality or real user intent
accuracy. Next: typed structured output and allowlisted tool orchestration
with independent validation and read-only handlers.
