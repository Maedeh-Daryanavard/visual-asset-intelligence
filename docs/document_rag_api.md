# Local evidence-first document API

## Development decisions

The 14-question paired CPU experiment found the reference in the top ten
retrieved chunks for all 12 answerable questions. Top-five reference hit was
10/12. The two unanswerable controls were insufficient for a general claim
about abstention. Qwen's evidence selection answered both controls incorrectly;
RoBERTa abstained on both, but also failed to answer most answerable questions.

| Method | Answerable questions answered | Anchor-supported | Correct control abstention | Wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| Qwen evidence selection | 12/12 | 2/12 | 0/2 | 442.69 |
| RoBERTa split passages | 3/12 | 2/12 | 2/2 | 57.77 |
| RoBERTa full chunks | 2/12 | 1/12 | 2/2 | 39.99 |

Anchor support is an authored evidence metric, not semantic answer accuracy.
All 14 records in each experiment passed structural citation integrity,
including abstentions with empty citations. No operational failures occurred.
No threshold was tuned based on these 14 development questions.

The API therefore defaults to document retrieval with exact source excerpts.
An explicitly enabled experimental answer mode uses the original pinned
RoBERTa split passages and unchanged margin 3.0. Source search always
returns the original full retrieved chunks independently of any selected
answer. No LLM-generated factual summary is served by this endpoint.
The Qwen selection prototype and both reader experiments remain available
as offline research/benchmark implementations.

## API registration

In `src/visual_asset_intelligence/main.py`, import the router at module level
with other API imports, and include it immediately after the existing
generation router inclusion:

```python
from visual_asset_intelligence.api.document_rag import router as document_rag_router
```

```python
app.include_router(document_rag_router)
```

Do not replace the rest of the main application or change its lifecycle.
There are no model loads or database connections at router import.

## Configuration

Run from the repository root. Document RAG is disabled by default. To enable:

```powershell
$env:HF_HOME = "D:\AIModels\huggingface"
$env:HF_HUB_CACHE = "D:\AIModels\huggingface\hub"
$env:HF_HUB_OFFLINE = "1"
$env:VAI_RAG_ENABLED = "1"
$env:VAI_RAG_EXPERIMENTAL_QA = "1"
$env:VAI_RAG_ARTIFACT_DIR = "outputs/evaluation/rag"
$env:VAI_RAG_THREADS = "4"
python -m uvicorn visual_asset_intelligence.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Set experimental QA to 0 for the intended default dashboard configuration.
Search still works without loading RoBERTa. These environment values are
server configuration, not request parameters. Config reports configured,
not model readiness. Actual artifacts and cached models are validated at
query time; missing/stale sources or incomplete storage fail closed.

The process opens existing dedicated document storage for a query, verifies
vectors and provenance, and closes it. MiniLM is closed before optional QA.
The API does not ingest files, modify catalog data, upsert vectors, run SQL,
call assistant tools, or permit model downloads. It does not read the authored
benchmark labels or previous reports. It does not serve arbitrary file paths.
A per-process nonblocking lock rejects overlapping RAG queries (429); it is not
a global lock shared with the existing image or generation endpoints.
Run a single local worker, bound to loopback, and avoid concurrent inference
from other routes on a resource-constrained system. There is no multi-user
authentication, distributed rate limiting, or hosted-service isolation.

## Endpoints

- `GET /rag/config`: feature flags, default mode, retrieval method, top_k,
  and configured experimental reader metadata. No absolute file paths.
- `POST /rag/query`: strict JSON question and optional mode. A question
  contains 1–512 characters. Client-supplied paths, arbitrary model names,
  retrieval caps or SQL are not API parameters. The text is never executed.

Default request:

```json
{"question":"How long is an unconfirmed assistant plan valid?"}
```

This returns `status: search_results`, no answer, no answer citations and
up to ten `related_sources` with relative name, hash, chunk, coordinates
and exact text. Search results can be unrelated. Rank scores are not
answer confidence. The optional mode is:

```json
{"question":"What upper bound on decoded image pixel count does the generation architecture enforce?","mode":"experimental_qa"}
```

If the reader passes its fixed margin, the response contains an exact
short span, one verified answer citation, reader metadata, and the same
source results. Otherwise its status is abstained, answer/span are null,
and answer citations are empty; source results remain available. No passage
is automatically selected as the answer. Experimental source/answer
integrity does not guarantee semantic correctness.

HTTP 422 means invalid request or unsupported reader question token length;
429 means document runtime busy; 503 means disabled, invalid configuration,
unavailable artifacts/models, or failed processing. Errors use generic
messages without local paths. Successful responses use no-store.

## Real API validation

With the server running, use another terminal (repository root):

```powershell
python -m scripts.check_rag_api --artifact-dir outputs/evaluation/rag --experimental-qa --base-url http://127.0.0.1:8000 --output outputs/evaluation/rag/rag_api_validation.json
```

Omit --experimental-qa if the server reader is disabled. The smoke check
verifies the source contract against the actual corpus, includes positive
and negative development probes, rejects malformed input and checks corpus
and embedding-cache fingerprints remain unchanged. The two reader quality
probes are reported separately from successful API execution.

Preserve prior evaluation reports. Do not edit the existing indexed source
documents (including README) before this validation; edits make the existing
corpus stale and require a separately rebuilt index. This document is not
added to the original development corpus. Later final evaluation should
use new held-out questions and more challenging controls.
