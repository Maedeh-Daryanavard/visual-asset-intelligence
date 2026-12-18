# Local multimodal assistant dashboard

Issue #76, conversational workspace for the existing visual intelligence API.

Open **AI Assistant** from the dashboard home page or Streamlit navigation.
The Asset Explorer's **Ask assistant** action passes an indexed asset ID
and backend identity into the workspace. It does not submit a request.

## Interaction

- Image catalog: enter an English request, optionally provide an indexed image
  ID, an explicit result limit or a scene. Review the exact tool name and
  arguments. Confirm or cancel the plan; no tool is run during preview.
- Image search and recommendations display actual indexed image previews and
  server-returned scores, not LLM-invented rankings. Select an image result as
  explicit context for a later request. Asset details, aesthetic predictions,
  generated visual observations and controlled catalog queries remain distinct.
- Documents: search indexed project documents with the default Hybrid RRF
  retrieval mode. Search excerpts are not generated answers.
  If separately enabled by the operator, experimental extractive QA displays
  its answer span and verified citation or abstains. Related source excerpts
  remain separate in both outcomes.
- The latest 12 turns are retained in the browser's Streamlit session only.
  They are not passed back as LLM conversational memory. Clear conversation
  after cancelling or completing a pending plan. No conversation is persisted.
  A backend URL change discards local history, approval and asset context.

The server owns approval tokens and dispatch. The dashboard keeps at most one
local pending approval, never renders the token or sends replacement arguments
with execution, uses a conservative local expiration, and discards the token
before execution or cancellation. A timeout or invalid response is reported as
an unverified outcome rather than retried. Server approval may remain pending
until expiration if cancellation cannot be verified or the session is lost.
No arbitrary SQL, arbitrary tool, file path, model setting or hosted LLM
credential is accepted through this UI.

Model and retrieval provenance is shown as structured evidence. A valid
citation is not a guarantee of correct semantic answering. Generated VLM
observations are not ground-truth labels; aesthetic scores are stored model
predictions. The assistant recommendation tool does not use a personal
preference profile. General free-form answer synthesis is not implemented.

## CPU-local startup

Use the previously verified 872-asset evaluation database, vector store and
model version. Prepare the separate current release corpus and index using
[the document setup](rag_corpus.md); preserve the original frozen experiment.
Start the backend from the repository root in one terminal:

```powershell
$r = Get-Content outputs/evaluation/llm/live_agent_tools.json -Raw | ConvertFrom-Json
$env:HF_HOME = "D:\AIModels\huggingface"
$env:HF_HUB_CACHE = "D:\AIModels\huggingface\hub"
$env:HF_HUB_OFFLINE = "1"
$env:VAI_DB_NAME = "visual_asset_intelligence_evaluation"
$env:VAI_VECTOR_STORAGE = "outputs/evaluation/vector_store"
$env:VAI_ASSISTANT_ENABLED = "1"
$env:VAI_ASSISTANT_ROUTING_MODE = "rules"
$env:VAI_ASSISTANT_AESTHETIC_MODEL_VERSION = $r.aesthetic_model_version
$env:VAI_RAG_ENABLED = "1"
$env:VAI_RAG_EXPERIMENTAL_QA = "0"
$env:VAI_RAG_ARTIFACT_DIR = "outputs/evaluation/rag_v030"
$env:VAI_RAG_THREADS = "4"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
python -m uvicorn visual_asset_intelligence.main:app --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal:

```powershell
$env:VAI_API_URL = "http://127.0.0.1:8000"
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

The rules-only configuration avoids loading Qwen for routing. Search still
uses existing image/document embedding models where appropriate. Avoid
simultaneous inference requests, and stop the backend before running standalone
commands that open the same local Qdrant storage. To try the experimental
reader, restart the backend with VAI_RAG_EXPERIMENTAL_QA=1 after checking
available RAM. The local locks are not shared across every inference route.

## Tests

```powershell
python -m pytest tests/test_dashboard_assistant_client.py tests/test_dashboard_assistant_state.py tests/test_dashboard_assistant_ui.py tests/test_dashboard_api_client.py -q
```

Tests validate the actual API response schemas, request payloads, preview
and confirmation lifecycle, cancellation, expiry, no retry after a failed
execution, backend changes, document citation contracts and mocked Streamlit
interactions. They do not execute or download models. The real API and UI
smoke test against the local evaluation database is separate.

This dashboard and its backend are intended for trusted local development,
not authenticated multi-user deployment. Do not expose either service
publicly. The v0.3.0 documentation refresh requires the new release document
index. See the [Phase 3 evaluation](evaluation/phase3_results.md) for the frozen
experiment results and reproduction instructions.
