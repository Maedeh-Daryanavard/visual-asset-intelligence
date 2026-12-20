# Interactive explainability workspace

Open **Explainable AI** from the Streamlit home or sidebar. The dashboard uses
the existing read-only /xai endpoints; it does not load IAQA, retrieval or LLM
models itself.

## Start the workspace

Use the [main dashboard setup](dashboard.md) and activate the project virtual
environment. Ranking explanation does not need online vision inference once
a complete recommendation response has been captured. For Visual LIME,
install the existing vision, IAQA, database and XAI extras and configure the
prepared database, registered images and checkpoint paths. In the backend
terminal, set the evaluation database and existing vector store only when
using the evaluation catalog:

```powershell
$env:VAI_DB_NAME = "visual_asset_intelligence_evaluation"
$env:VAI_VECTOR_STORAGE = "outputs/evaluation/vector_store"
$env:VAI_XAI_VISUAL_ENABLED = "1"
$env:VAI_IAQA_ENABLED = "1"
$env:VAI_IAQA_DEVICE = "cpu"
$env:VAI_IAQA_THREADS = "4"
$env:HF_HUB_OFFLINE = "1"
python -m uvicorn visual_asset_intelligence.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Set the existing local Hugging Face cache location as appropriate. Visual LIME
must be explicitly enabled and match the stored prediction; the ranking
explanation operations remain independent of it. Do not run standalone
indexing commands while the backend owns the vector store.

In a second terminal:

```powershell
$env:VAI_API_URL = "http://127.0.0.1:8000"
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

## Ranking evidence

Choose either the last completed recommendation captured in the current Streamlit
session from the same API URL or upload a complete recommendation API response
(JSON, at most 2 MiB). For example:

- outputs/evaluation/xai/standard_response.json
- outputs/evaluation/xai/personalized_response.json

The workspace shows the recorded and original candidate counts. All numerical
explanations are conditional on the returned candidates only. An evidence hash
identifies the canonical submitted response; it does not authenticate the
source of an uploaded file.

- **Attribution:** select a target and, when available, another returned rank.
  Inspect the actual weighted contributions, reconstruction residual, missing
  components, and ranking difference. Nested preference contributions are not
  extra points.
- **Reference SHAP:** select one or more distinct references (up to 20).
  The backend requires equivalent effective weights and compatible preference
  evidence. Values are relative to the selected empirical reference set.
- **What-if:** change relative criterion weights and the targets of captured
  active preferences. The backend replays only the recorded candidate set;
  predicted features and context remain fixed. Scores and rank movement are
  shown together. Unsupported settings are rejected by the backend.
- **Counterfactual:** choose an asset, a desired rank, and an available
  normalized feature. This uses the original settings, not the current
  what-if scenario. A found change satisfies the requested rank on the
  configured 0.001 grid; unreachable and already-satisfied goals are distinct.

## Visual LIME

Enable the existing visual XAI backend and IAQA runtime before using this mode.
Enter a registered 64-character asset ID and optionally its pinned
sha256 model version (the recorded ranking table provides both).
Choose segmentation, requested region count, perturbation baseline, sample
count and seed. Defaults are 24 requested regions, 128 samples and seed 42;
actual region count can differ.

Click **Generate visual explanation**. One CPU request may take a minute
or more and returns all 12 model outputs with shared perturbation inference.
Original image, segmentation boundaries and the selected output overlay are
presented side by side. Green/red overlays indicate positive/negative
coefficients and are individually scaled per output. The signed coefficient
chart and held-out fidelity metrics preserve the original numeric scale;
negative and undefined R² are not replaced with positive values.
The backend validates the checkpoint, original prediction parity and fixed
scene. These are local perturbation explanations, not causal evidence or
human judgments.

Changing the displayed output after a completed request does not invoke IAQA
again. Request controls, evidence content and backend URL identify a result.
Changing any of them hides mismatched prior results until explicit execution.
Only the latest result per operation is retained in Streamlit session state;
no report files or database rows are written by the frontend. A failed
explicit request clears the prior result for that operation.

## Cross-page navigation

The Recommendations page offers **Explain ranking** on every returned card.
The dashboard transfers the selected rank, asset ID, backend URL and canonical
response hash. The destination uses precisely the recorded recommendation from
the current session, not a new retrieval call or a response from another
backend. Attribution is selected initially; the target rank is preselected and
shared between target-based ranking operations. If the recorded response has
changed, the handoff is discarded with a warning instead of substituting
different evidence.

The Recommendations page also offers **Explain image (LIME)** on cards with
a valid registered asset and a stored, pinned aesthetic model version. It
opens Visual LIME with both fields populated. The Aesthetic Intelligence page
offers the same action after **Load prediction** for a matching stored asset.
An uploaded image prediction is not a registered catalog prediction and does
not receive this action. Missing or unpinned predictions cannot be transferred.
Manual upload of a recorded recommendation response and manual entry of
catalog IDs remain available on the XAI page.

Navigation only fills inputs; click the required Run or Generate button to
execute an explanation. The one-shot selection is consumed before widget
creation. When the connected backend URL changes, prior selection context
and session explanation results are cleared. Visual LIME availability and
checkpoint/prediction parity are still verified by the backend.

### Manual integration check

1. Start the evaluation backend with its existing evaluation vector store,
   evaluation database, CPU IAQA and visual XAI enabled.
2. Open Recommendations, generate a text-query ranking, and choose
   **Explain ranking** on a non-first result. Verify its rank is selected
   and no new explanation is executed until confirmation.
3. Return to Recommendations. Choose **Explain image (LIME)** for a result
   that has a stored prediction. Verify the exact selected asset ID and
   model version before generating a visual explanation.
4. Open Aesthetic Intelligence, load a registered prediction, and choose
   **Explain image (LIME)**. Verify the stored asset and version are prefilled.
5. Switch to Upload image. The stored-prediction Visual LIME action must not
   be shown. No image upload is registered by the dashboard.

The model-free handoff tests cover wrong-backend, wrong-asset, changed-evidence,
missing-version and invalid-rank requests. Streamlit tests probe both incoming
and outgoing navigation without real model execution.


## Automated regression

```powershell
python -m pytest tests/test_xai_api.py tests/test_xai_visual_api.py tests/test_xai_dashboard.py tests/test_xai_navigation.py -q
```

Tests use synthetic ranking evidence, fake model predictions and mocked HTTP.
The dashboard job runs these contracts without research checkpoints, a live
database or a vector store. Actual-model HTTP validation and the stratified
fidelity benchmark remain separate local engineering experiments. See the
[XAI API guide](xai_api.md) and [evaluation report](evaluation/xai/report.md).
The application is local and unauthenticated; do not expose it directly on
an untrusted network.
