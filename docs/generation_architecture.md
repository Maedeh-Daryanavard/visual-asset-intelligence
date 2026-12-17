# Phase 3: Multimodal generation architecture

**Scope:** Issue #68 — provider-neutral foundation. This stage implements
contracts, configuration, lazy dispatch, offline mock adapters and a read-only
configuration endpoint. It does not yet implement actual VLM captioning,
LLM inference, tool calling, SQL generation or retrieval-augmented generation.

## Design

```mermaid
flowchart TD
    A["Future metadata and assistant workflows"] --> B["GenerationService"]
    C["GenerationSettings"] --> B
    B --> D["ProviderRegistry"]
    D --> E["TextProvider"]
    D --> F["VisionProvider"]
    E --> G["Mock text adapter"]
    F --> H["Mock vision adapter"]
    E -.-> I["Future local / cloud LLM adapters"]
    F -.-> J["Future local / cloud VLM adapters"]
    B --> K["Validated response and provenance"]
```

The existing DINOv2 and CLIP retrieval, IAQA predictions, scene classification,
PostgreSQL, Qdrant and recommendation engine remain independent. Generation
will augment those sources, not replace their scores with language-model
estimates. Future workflows should distinguish retrieved evidence, specialized
model predictions and generated descriptions.

| Module | Responsibility |
|---|---|
| `schemas/generation.py` | Bounded request, response, usage and provenance contracts |
| `generation/config.py` | Independent text and vision configuration |
| `generation/providers.py` | Explicit adapter interfaces and registry |
| `generation/image_input.py` | Validate decoded single-frame image bytes |
| `generation/mock.py` | Deterministic synthetic adapters for offline tests |
| `generation/service.py` | Lazy dispatch, resource and output validation |
| `generation/errors.py` | Domain errors with safe public messages |
| `api/generation.py` | Read-only registration status |

Adapters are explicitly registered by trusted application code. The adapter
category (mock, local or cloud) is registration metadata, not inferred from
its name. An unknown provider may be configured but cannot be initialized.
Adapters must implement the appropriate interface, enforce generation
limits in their runtime, and release owned resources when closed.

## Configuration

Set these process environment variables before constructing the service.

| Variable | Default | Description |
|---|---|---|
| `VAI_LLM_PROVIDER` | disabled | Registered text adapter |
| `VAI_LLM_MODEL` | unset | Required when text generation is enabled (mock has a default) |
| `VAI_VLM_PROVIDER` | disabled | Registered vision adapter |
| `VAI_VLM_MODEL` | unset | Required when vision generation is enabled (mock has a default) |
| `VAI_LLM_MAX_OUTPUT_TOKENS` | 256 | Text request token ceiling |
| `VAI_VLM_MAX_OUTPUT_TOKENS` | 256 | Vision request token ceiling |
| `VAI_LLM_TIMEOUT_SECONDS` | 120 | Text adapter timeout |
| `VAI_VLM_TIMEOUT_SECONDS` | 120 | Vision adapter timeout |
| `VAI_GENERATION_ALLOW_CLOUD` | false | Explicit opt-in before a cloud adapter can initialize |

Generation settings read only the listed process environment variables.
They do not require PostgreSQL settings, read the database .env file, or
load model SDKs. No new dependency or database migration is required.
No local or cloud model is registered at this stage.

## Offline validation

From the repository root:

```powershell
python -m scripts.check_generation_providers
python -m scripts.check_generation_providers --mock-smoke
python -m pytest tests/test_generation_schemas.py tests/test_generation_config.py tests/test_generation_service.py tests/test_generation_api.py -q
```

The first command reports disabled providers unless explicitly configured.
The second constructs an isolated mock service, generates one synthetic
text response and one synthetic image-conditioned response, and verifies
their provenance, structured JSON and image dimensions. It creates no real
caption or prediction and performs no network request or model download.

`GET /generation/config` reports `disabled`, `adapter_unavailable`,
`cloud_blocked` or `registered` for each task. Registered means an adapter
factory exists, not that weights or credentials have been validated.
Invalid environment configuration yields HTTP 503. The endpoint does not
initialize adapters or expose inference, raw inputs or credentials.

## Resource and trust boundaries

- Defaults are disabled, local-first and offline.
- One active request and one active adapter per service instance.
  A concurrent request is rejected rather than queued. Switching tasks
  closes the previous adapter before constructing the next.
- This is not a process-wide or machine-wide memory limit. Other service
  instances and existing vision models can consume additional memory.
  Future inference endpoints must share a process-local service and
  manage its startup and shutdown lifecycle.
- Prompts are limited to 4,096 characters; conversations to 16 messages
  and 16,384 total characters. The portable output token ceiling is 1,024.
  Actual token budgets must be enforced by each real adapter.
- Images must be decoded, single-frame JPEG, PNG, WebP or BMP bytes,
  bounded to 25 MiB and 25 million pixels. No remote URL or filesystem
  path is accepted by the image contract.
- JSON output must be an object with unique keys and finite numbers.
  Task-specific metadata validation will be added later.
- Reported output token counts are checked; unknown counts are null.
  Timings cover dispatch and inference, including lazy initialization
  where applicable.
- Timeouts are forwarded to adapters. The service does not forcibly
  interrupt native model execution; real runtime cancellation and
  resource management must be implemented and tested in subsequent work.
- Cloud opt-in does not itself authorize disclosure of private assets.
  Credential handling, consent and data transmission controls belong to
  the future cloud integration. No network-capable adapter ships here.
- Generation responses are data, not executable commands. Future tool
  execution and SQL access require separate allowlists and authorization.
- Mock results are labeled by provenance and must never be treated as
  empirical VLM/LLM predictions.

## Next implementation stages

1. Select and benchmark a CPU-feasible vision-language adapter on a small
   image sample; validate structured metadata and record model provenance.
2. Persist generated metadata separately from specialized IAQA predictions.
3. Add a text adapter, controlled tool routing and read-only SQL reasoning.
4. Implement document ingestion, retrieval, evidence-grounded answers,
   and assistant integration.
5. Evaluate generation quality, grounding, latency and resource usage.

The development machine has about 16 GB total RAM, approximately 4.8 GB
available during the system inventory, and no CUDA device. Model selection
and quantization must therefore be based on measured available memory and
runtime compatibility. Do not download or load large models in this
foundation stage.
