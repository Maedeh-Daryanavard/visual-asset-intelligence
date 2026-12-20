# Explainable AI HTTP API

The API exposes the existing exact ranking attribution, reference-relative
SHAP, what-if replay and single-feature counterfactual implementations. All
results describe the client-supplied **recorded recommendation response**, not a
new retrieval, an authoritative current catalog state, or an image-edit action.
No database, model or vector-store dependency is required by the ranking handlers.

## Routes

| Method | Path | Payload fields besides `recommendation` |
|---|---|---|
| GET | `/xai/config` | None |
| POST | `/xai/ranking/attribution` | Optional `compare_ranks`: two distinct returned ranks |
| POST | `/xai/ranking/shap` | `target_rank`, `reference_ranks`: 1–20 distinct compatible references |
| POST | `/xai/ranking/what-if` | Optional `scenario`: existing `Scenario` schema |
| POST | `/xai/ranking/counterfactual` | `goal`: existing `Goal` schema |

Every ranking POST includes the complete, unchanged `RecommendationResponse` obtained
from `/recommendation/recommend` or an existing captured response. Do not send
only a list of IDs, raw image paths or a compact table of scores. The `result`
field preserves the versioned output of the corresponding tested numerical
implementation. The envelope also includes `operation`, `evidence_origin`,
`evidence_sha256` (SHA-256 of the normalized, canonical JSON recommendation), and
`evidence_authenticated: false`. A successful audit checks numerical consistency;
it does not authenticate client data. The hash identifies the normalized input,
not the source file bytes or the current database state.

The API accepts at most 100 candidates, 20 SHAP references, 11 preference
attributes per result and 2 MiB of request body. Only one numerical computation
runs concurrently per process. The routes return `422` for incorrect schemas or
inconsistent evidence, `413` for oversized bodies, and `429` when busy. Responses
are not cached. They neither invoke arbitrary code nor write source results.

All what-if and counterfactual results remain conditional on the returned set;
unreachable and already-satisfied goals are valid outcomes. The goal is solved
under the original settings, not relative to the output of a separate what-if
request. Visual LIME uses its separate opt-in catalog-backed contract below.
The application remains intended for trusted local development; this is not
public deployment authentication or a general server-wide resource limit.

## Validation

Start the API with the existing development environment. Swagger at
`http://127.0.0.1:8000/docs` lists the routes under **Explainable AI**.
The following command verifies the live API against pure functions using the
actual previously recorded ranking evidence (two compatible captured result sets):

```powershell
python -m scripts.check_ranking_xai_api `
    --input outputs/evaluation/xai/standard_response.json outputs/evaluation/xai/personalized_response.json `
    --base-url http://127.0.0.1:8000 `
    --output outputs/evaluation/xai/ranking_api_validation.json
```

This test never requests new recommendation results. The HTTP results are
checked against the offline numerical implementations, including digest
consistency and rejection of manipulated evidence. It does not evaluate new
predictive quality. For more information see [architecture](xai_architecture.md),
[SHAP](xai_shap.md), [what-if](xai_counterfactual.md) and [evaluation](xai_evaluation.md).


## Visual LIME: `POST /xai/visual/lime`

This is a live local explanation of the specialist **IAQA regression outputs**,
not of the recommendation score. Unlike the ranking routes, this operation
requires PostgreSQL asset/prediction records, the local IAQA and scene checkpoints,
CPU inference dependencies and the optional `xai` extra. It is disabled by default.
Enable explicitly when starting the API:

```powershell
$env:VAI_XAI_VISUAL_ENABLED = "1"
$env:VAI_IAQA_ENABLED = "1"
$env:VAI_IAQA_DEVICE = "cpu"
$env:VAI_IAQA_THREADS = "4"
$env:HF_HUB_OFFLINE = "1"
```

`GET /xai/config` reports the separate `visual_lime` configuration. `configured`
means prerequisites appear present, not that weights or database records were
already loaded/validated. Ranking explanations remain independent of these settings.

Request fields:

| Field | Default / contract |
|---|---|
| `asset_id` | Required SHA-256 ID of an existing registered image |
| `model_version` | Optional exact `sha256-...` IAQA checkpoint fingerprint |
| `segmentation` | `slic` (default), or explicit `grid` |
| `regions` | 24; integer 8–48, actual segmentation may differ |
| `samples` | 128; integer 64–256, subject to unique-mask/train feasibility |
| `seed` | 42; unsigned 32-bit integer |
| `baseline` | `region_mean` (default) or `gray` |

No client file paths, URLs, uploaded images, model names, scene overrides, or
arbitrary model parameters are accepted. The API reads the existing asset path
within `data/raw/images`, hashes the exact bytes that are decoded, limits file
size to 25 MiB and source resolution to four million pixels, and selects the
latest stored prediction matching the loaded checkpoint. It checks all eleven
attributes plus the overall score against the original mask (absolute tolerance
`1e-4`), before proceeding with perturbations. The scene index is taken from the
stored matching prediction. A changed image, incompatible checkpoint, scene or
score yields `409`; a missing asset or stored prediction yields `404`; an image
outside the allowed root yields `403`. Infeasible masks yield `422`, size limits
`413`, unconfigured/unavailable inference `503`, and a busy process `429`.

One inference matrix provides all twelve local surrogates, with held-out fidelity
metrics (negative/undefined R² preserved). Results contain original and segment
boundary PNG previews plus one signed overlay per target, encoded as base64
with longest edge at most 384 pixels. Only preview rendering is resized; input
perturbation and inference retain original source dimensions. No artifact files
are written by the server, no catalog records are mutated, and no new model is
loaded independently of the shared IAQA service. A process-local visual slot and
the shared IAQA inference lock prevent concurrent explanation/model use. Standard
IAQA requests may wait while LIME holds that lock. The route is synchronous and
can take roughly a minute or longer on CPU; a client disconnect does not cancel
an already-running computation. Use one worker and a patient request timeout.

Green/red overlays show positive/negative **local surrogate coefficients** with
per-target normalization; they are not causal attribution, probabilities or
cross-target importance. Fidelity is specific to the sampled perturbations. See
[visual LIME](xai_visual_lime.md) and [evaluation](xai_evaluation.md).

### Live validation with registered evidence

```powershell
python -m scripts.check_visual_xai_api `
    --input outputs/evaluation/xai/personalized_response.json `
    --rank 1 `
    --regions 24 `
    --samples 128 `
    --seed 42 `
    --base-url http://127.0.0.1:8000 `
    --output-dir outputs/evaluation/xai/visual_api_rank1
```

The script checks rejection of malformed controls, source/model/scene identity,
all twelve prediction parities, shared model-call accounting, held-out metrics,
bounded PNG previews and unchanged catalog counts. It saves the inspected
previews and JSON to a **new local output directory**. Successful completion is
not a fidelity threshold or a new population-level evaluation.


## Integration and recorded HTTP probes

The [interactive dashboard](xai_dashboard.md) uses these contracts directly;
it checks the returned evidence digest, retains results only for matching
inputs and requires a separate explicit action to run an explanation.
Navigation from Recommendations and Aesthetic Intelligence preselects the
recorded rank or matching stored asset and pinned model version.

The development ranking API smoke check passed all four operations for both
the standard and personalized recorded responses, and rejected tampered
scores, duplicated ranks and client-controlled paths. The actual-model visual
API smoke check covered one previously ranked registered asset (rank 1 of
the personalized response), 24 requested regions, 128 samples and seed 42.
The original scores were checked for all twelve targets, all targets shared
128 calls, and prediction/asset counts were unchanged. The reported CPU wall
time was 52.68 s; held-out weighted R² for overall score, ColorHarmony and
Symmetry was respectively 0.8210, 0.8047 and 0.7268. This single-image probe
validates integration under the recorded conditions, not population-level
quality or causal visual explanations.

For offline regression (no research checkpoints or dataset required):

```powershell
python -m pytest tests/test_xai_api.py tests/test_xai_visual_api.py tests/test_xai_dashboard.py tests/test_xai_navigation.py -q
```

The dashboard dependency CI job exercises these tests with fake predictors
and mocked HTTP. Install the dashboard and database extras to exercise the
interactive tests and the shared inference-lock test, respectively. The
optional XAI/evaluation job covers SLIC, visual stability and aggregate
reporting. Live API and actual-model validation remain separate local checks.
