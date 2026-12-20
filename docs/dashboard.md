# Interactive intelligence dashboard

The Streamlit dashboard is a local interface to the FastAPI backend. It
provides access to the existing retrieval, aesthetic prediction,
recommendation, preference, assistant, document and XAI APIs without loading
the models in the frontend or opening Qdrant directly.

## Install

From the repository root, activate the project virtual environment and
install the relevant extras:

```powershell
python -m pip install -e ".[dev,vision,retrieval,database,dashboard]"
```

Install the IAQA inference extra and configure the research checkpoints
when uploaded-image aesthetic analysis is required. Stored prediction
inspection and recommendation do not require loading the IAQA model.

```powershell
python -m pip install -e ".[iaqa]"
```

Follow the [model card](iaqa_model_card.md), [dataset management](dataset_management.md)
and [incremental evaluation pipeline](incremental_evaluation_pipeline.md)
guides to configure the models and register images.

## Select the library

The backend uses PostgreSQL for metadata, predictions and profiles, and
a shared local Qdrant client for the DINOv2 and CLIP collections.
Both stores must describe the same library. Images must remain available
under `data/raw/images/`; removing images does not remove previously
registered metadata or vectors.

| Environment variable | Purpose |
|---|---|
| `VAI_DB_NAME` | PostgreSQL database name (configured through the existing settings). |
| `VAI_VECTOR_STORAGE` | Optional existing Qdrant storage directory. Without an override, the original default is used. |
| `VAI_IAQA_ENABLED` | Enable online aesthetic inference when checkpoints are configured. |
| `VAI_XAI_VISUAL_ENABLED` | Explicitly enable registered-prediction Visual LIME when IAQA prerequisites are available; disabled by default. |
| `VAI_API_URL` | Dashboard-side backend URL; defaults to `http://127.0.0.1:8000`. |

For a prepared evaluation library, stop the API and any standalone Qdrant
commands first. In the **backend terminal**, from the repository root:

```powershell
$env:VAI_DB_NAME = "visual_asset_intelligence_evaluation"
$env:VAI_VECTOR_STORAGE = "outputs/evaluation/vector_store"

if (-not (Test-Path $env:VAI_VECTOR_STORAGE -PathType Container)) {
    throw "Evaluation vector storage is missing."
}

python -m uvicorn visual_asset_intelligence.main:app --host 127.0.0.1 --port 8000
```

Run the following in a **second terminal** to verify the connected library:

```powershell
$r = Invoke-RestMethod "http://127.0.0.1:8000/recommendation/stats"
$r | Select-Object total_assets, dinov2_vectors, clip_vectors, aesthetic_predictions, attribute_predictions, aesthetic_coverage_percent
```

For the prepared 872-image evaluation subset, the expected counts are
872 registered assets, 872 DINOv2 vectors, 872 CLIP vectors, 872 aesthetic
predictions, 9,592 attribute predictions and 100% prediction coverage.
Different counts indicate another library or an incomplete preparation.
Do not rerun indexing or inference while the server owns that Qdrant
directory.

Launch the frontend in the second terminal:

```powershell
python -m streamlit run frontend/app.py
```

Open the URL printed by Streamlit. If port 8501 is occupied, Streamlit may
use another port. To stop the application, press Ctrl+C in both terminals.
After stopping the backend, remove the temporary environment overrides
in the backend terminal:

```powershell
Remove-Item Env:VAI_DB_NAME -ErrorAction SilentlyContinue
Remove-Item Env:VAI_VECTOR_STORAGE -ErrorAction SilentlyContinue
Remove-Item Env:VAI_IAQA_ENABLED -ErrorAction SilentlyContinue
Remove-Item Env:VAI_XAI_VISUAL_ENABLED -ErrorAction SilentlyContinue
```

## Workspace pages

| Page | Usage |
|---|---|
| Overview | Check live service availability, counts and coverage. |
| Asset Explorer | Browse paginated metadata and thumbnails. Filter filename, image format and orientation. Open search, aesthetic analysis or recommendation using a registered asset. |
| Intelligent Search | Use uploaded or indexed visual references, text queries, indexed image + text or uploaded image + text. Configure top K, thresholds, fusion weights and supported metadata filters. |
| Aesthetic Intelligence | Read the latest stored prediction for a registered image or analyze a new upload transiently. View overall score, scene, confidence and eleven attributes. |
| Explainable Recommendations | Choose text, indexed image or combined queries, target scene, a stored prediction model version, missing-data policies and ranking weights. Add inline or stored preferences. Inspect contributions and attribute matches. |
| Preference Profiles | Create, update and explicitly delete reusable profiles. Profile targets and importance values use a normalized 0–1 scale. |
| Evaluation Analytics | Inspect the published aggregate prediction, paired ranking, preference and warm latency results. Change the evaluation cutoff and metric without rerunning experiments. |
| AI Assistant | Preview and confirm supported catalog operations; search document sources using the opt-in local services. |
| Explainable AI | Audit recorded ranking contributions, relative SHAP, what-if replay, one-feature counterfactual and opt-in stored-prediction visual LIME. |

The Asset Explorer uses the read-only `GET /assets` and
`GET /assets/{asset_id}` endpoints. Public metadata intentionally omits
server-local paths. Thumbnail access remains restricted to indexed
images below the configured image directory used by the existing API.

The recommendation interface displays the server's normalized scores,
effective weights and weighted contributions. It does not recompute the
ranking or invent explanations. Uploaded-image hybrid search is supported,
but uploaded-image recommendation is not available.

Open Explainable AI from the home page/sidebar or the action on a ranked
result or a loaded stored prediction. Navigation preselects the exact rank
or asset/model version and never starts inference. See the [XAI dashboard
guide](xai_dashboard.md) for local setup, scope and validation.

## Reproducibility and safety

The analytics page reads the checked-in
[`docs/evaluation/summary.json`](evaluation/summary.json).
It does not contact the backend, inspect raw dataset annotations or load
models. The reports describe the fixed AADB benchmark, not live
recommendation quality. The 872-image benchmark uses scene-level
relevance proxies and six synthetic profiles; see
[the evaluation protocol](recommendation_evaluation.md) for limitations.
The warm serial timing results are not concurrent HTTP throughput.

Browsing assets and stored aesthetic predictions is read-only. Uploaded
aesthetic predictions are transient. Preference profile creation,
updates and deletion write to the connected PostgreSQL database only
after explicit user actions. Profiles are not authenticated or scoped
to individual users. The dashboard and API are intended for trusted
local development, not unprotected public access.

## Tests

```powershell
python -m pytest tests/test_asset_browser_api.py tests/test_dashboard_api_client.py tests/test_dashboard_search_payloads.py tests/test_dashboard_recommendation_payloads.py tests/test_dashboard_evaluation_data.py tests/test_dashboard_storage_selection.py tests/test_dashboard_ui_smoke.py -q
```

For the XAI-specific UI and navigation checks, run:

```powershell
python -m pytest tests/test_xai_dashboard.py tests/test_xai_navigation.py -q
```

The tests cover request validation, metadata pagination and privacy,
HTTP errors, isolated vector storage path selection, aggregate report
validation and an offline evaluation page smoke test. Mocked API tests
and the UI smoke test do not require a live PostgreSQL server, Qdrant
storage, research checkpoints or dataset images. Optional-dependency
tests are skipped in minimal installations.
