# Visual Asset Intelligence

**Explainable, context-aware multimodal retrieval and personalized visual recommendations.**

Visual Asset Intelligence transforms image collections into searchable visual assets by combining pretrained vision models, natural-language retrieval, structured metadata, scene-aware aesthetic assessment, and interpretable recommendation algorithms.

The project extends doctoral research in image aesthetic quality assessment and adaptive deep learning toward production-oriented AI engineering. It integrates research models with persistent databases, REST APIs, automated testing, and reproducible CPU benchmarks. The explainability layer distinguishes mathematical recommendation-score explanations from local visual explanations of the underlying scene-aware aesthetic model.

**Project version:** v0.4.0 — Explainable AI & Counterfactual Analysis (Phases 0–4).

The Phase 4 release includes exact ranking and preference attribution, reference-relative SHAP, fixed-scene visual LIME, conditional what-if and counterfactual ranking, reproducible XAI evaluation, and read-only explanation APIs with an interactive dashboard. Follow the [release validation and publication procedure](docs/xai_release.md) for the final checks. See [GitHub Releases](https://github.com/Maedeh-Daryanavard/visual-asset-intelligence/releases) for published tags.

- [Recommendation evaluation (Phase 2)](docs/evaluation/results.md)
- [Multimodal assistant evaluation (Phase 3)](docs/evaluation/phase3_results.md)
- [Comprehensive XAI evaluation (Phase 4)](docs/evaluation/xai/report.md)

## Interactive intelligence dashboard

The Streamlit workspace includes a live library overview, a paginated asset explorer, five visual, semantic and hybrid search modes, stored and uploaded-image aesthetic analysis, explainable context-aware recommendations, preference profile management, and published evaluation analytics.

The AI Assistant offers confirmed image catalog operations and document source search. The shared navy theme keeps controls, image evidence and evaluation charts consistent across the workspaces. See the [dashboard guide](docs/dashboard.md), [assistant setup](docs/assistant_dashboard.md) and [visual design](docs/dashboard_redesign.md). The Explainable AI workspace provides ranking attribution, reference-relative SHAP, interactive what-if and counterfactual analysis, and opt-in visual LIME for stored predictions. Recommendations and Aesthetic Intelligence can open it with the selected rank or pinned asset/model version. See the [XAI dashboard guide](docs/xai_dashboard.md).


## Earlier dashboard screenshots (v0.2.0)

These screenshots illustrate the earlier v0.2.0 release. The v0.3.0 shared dark theme and AI Assistant are retained in v0.4.0, which adds the interactive Explainable AI workspace.

### Dashboard Overview
![Dashboard Overview](docs/images/dashboard-overview-v020.png)
### Intelligent Search
![Intelligent Search](docs/images/multimodal-search-v020.png)
### Explainable Recommendations
![Personalized Recommendations](docs/images/personalized-recommendations-v020.png)
![Recommendation Explanations](docs/images/personalized-recommendations2-v020.png)
### Evaluation Analytics
![Evaluation Analytics](docs/images/evaluation-analytics-v020.png)
## Implemented capabilities

| Component | Capabilities |
|---|---|
| Image ingestion | Validation, corrupted-image detection, SHA-256 deduplication, structured metadata extraction |
| Visual retrieval | DINOv2 ViT-S/14, normalized 384-dimensional embeddings, cosine similarity, indexed and uploaded-image queries |
| Semantic retrieval | CLIP ViT-B/32, shared 512-dimensional image/text embeddings, natural-language image search |
| Hybrid retrieval | Weighted Reciprocal Rank Fusion (RRF), configurable modality weights, PostgreSQL metadata filters, interpretable fusion contributions |
| Aesthetic intelligence | Scene-aware multi-task prediction, overall aesthetic score, 11 attributes, 10 scene categories, calibration and test-time augmentation |
| Context-aware recommendation | Retrieval, aesthetic quality and scene compatibility, configurable weights and missing-prediction policies |
| Evaluation | Dataset manifests, isolated 872-image evaluation, paired method comparisons, synthetic profile effects, exploratory robustness intervals and warm latency benchmarks |
| Personalized recommendation | Inline and persistent preference profiles, attribute targets and importance, weighted preference matching, attribute-level explanations |
| Local VLM metadata | Pinned CPU SmolVLM-256M/500M adapters, experimental captions, objects and scene observations, versioned PostgreSQL persistence, resumable extraction and a read-only evidence API |
| Local LLM and assistant | Pinned CPU Qwen2.5-0.5B, strict typed JSON validation, guarded routing and confirmation-based execution of seven read-only tools |
| Database reasoning | Six finite catalog operations, parameterized SQLAlchemy SELECT recipes, read-only PostgreSQL transactions and confirmed structured evidence |
| Document intelligence | Allow-listed Markdown ingestion, versioned chunks and MiniLM embeddings, BM25/dense hybrid retrieval, verified source excerpts and opt-in experimental extractive QA |
| Exact XAI attribution | Audited score reconstruction, realized criterion and preference contributions, signed pairwise rank differences and versioned provenance |
| Reference-relative SHAP | Exact empirical interventional Shapley values for compatible returned candidates, nested preference attribution and reference sensitivity |
| Visual XAI | SLIC-based region perturbations, weighted ridge LIME for overall score and 11 aesthetic attributes, held-out fidelity and multi-seed stability |
| Counterfactual analysis | Read-only what-if reranking and bounded single-feature grid search, with explicit found, already-satisfied and unreachable outcomes |
| XAI evaluation and reporting | Numerical replay, stratified visual evaluation, deletion/insertion controls, prediction caching, evidence integrity checks and aggregate reports |
| Data management | Qdrant vector collections, PostgreSQL metadata and prediction history, SQLAlchemy repositories, Alembic migrations |
| XAI service integration | Bounded read-only ranking and visual explanation endpoints; explicit execution, auditable recorded-response identity and direct navigation from recommendations and stored predictions |
| Application interfaces | FastAPI, Swagger UI, CLI tools, multipage Streamlit dashboard with asset exploration, multimodal search, aesthetics, recommendations, profiles, evaluation, AI Assistant and Explainable AI |
| Engineering | Pytest, Ruff, GitHub Actions, Dependabot, Docker builds and container smoke tests |

## System architecture

```mermaid
flowchart TD
    A[Image collection] --> B[Validation and deduplication]
    B --> C[DINOv2 and CLIP embeddings]
    B --> D[Scene classifier and aesthetic model]
    B --> E[(PostgreSQL)]
    C --> F[(Qdrant)]
    D --> E
    Q[Text or indexed image query] --> G[Hybrid retrieval and RRF]
    F --> G
    E -->|Metadata filters| G
    G --> H[Context-aware personalized reranking]
    E -->|Stored aesthetic predictions| H
    P[Inline or stored preference profile] --> H
    H --> I[Ranked assets and contribution explanations]
    I --> J[REST API and CLI]
    F --> K[Visual search API]
    E --> L[Aesthetic API]
    K --> M[Streamlit dashboard]
    L --> M
    J --> M
    E --> N[Read-only asset metadata and preference API]
    N --> M
    O[Published evaluation summary] --> M
    B --> V[Local SmolVLM metadata extraction]
    V --> W[Versioned generated observations]
    W --> E
    E --> X[Read-only visual metadata API]
    X --> M
    M --> AA[Guarded assistant plan and confirmation]
    AA --> AB[Seven read-only catalog tools]
    AB --> E
    AB --> F
    AC[Allow-listed project documents] --> AD[Chunking and MiniLM embeddings]
    AD --> AE[(Independent document Qdrant store)]
    AD --> AF[BM25 and dense hybrid retrieval]
    AE --> AF
    AF --> AG[Verified source excerpts]
    AG --> M
    AF -. Optional experimental QA .-> AH[Extractive reader and abstention]
    AH -.-> M
    I --> XA[Recorded-response exact ranking attribution]
    XA --> XS[Reference-relative SHAP]
    XA --> XC[Counterfactual and what-if replay]
    B --> XV[Local visual LIME]
    D -->|Fixed predicted scene and model| XV
    XA --> XE[Verified XAI evaluation and reports]
    XS --> XE
    XC --> XE
    XV --> XE
    XA --> XF[Bounded XAI REST API]
    XS --> XF
    XC --> XF
    XV -->|Opt-in catalog prediction and parity| XF
    XF --> XG[Interactive XAI workspace]
    I -. Selected rank and evidence .-> XG
    L -. Stored asset and checkpoint .-> XG
```

Uploaded-image queries are supported by visual and hybrid retrieval. Recommendation currently accepts text, indexed-image, and combined indexed-image/text queries. Recommendation uses stored aesthetic predictions rather than running the aesthetic model for every request. Phase 4 ranking XAI consumes recorded recommendation responses, while visual LIME explicitly invokes the specialist IAQA model on perturbed images and fixes the original predicted scene. The offline and interactive XAI workflows do not change production ranking, database records, or checkpoint weights. Visual LIME is enabled separately and checks the original prediction against the pinned checkpoint before perturbation.

## Local vision-language metadata (Phase 3)

The provider foundation supports deterministic offline mocks and real local vision inference with pinned SmolVLM-256M and SmolVLM-500M checkpoints. Generation is disabled by default; batch metadata extraction is explicitly invoked and does not require cloud inference. Generated observations are versioned separately from specialist aesthetic and scene-model predictions.

On the same ten CADB-matched validation images (CPU, four threads), the exploratory comparison produced:

| Measurement | 256M | 500M |
|---|---:|---:|
| Exact scene reference matches | 1/10 | 6/10 |
| Accepted object-response formats | 0/10 | 8/10 |
| Mean warm caption latency | 2334.7 ms | 5290.3 ms |
| Captions reaching the 64-token budget | 0/10 | 3/10 |

The 500M model was selected for the local extraction workflow, with sampled peak process RSS of approximately 3167 MiB in that validation run. Its separate ten-image persistence pilot matched only three scene references; object format acceptance is not object accuracy. Neither sample establishes model-wide quality or caption correctness.

Incremental extraction skips existing version identities without loading model weights, supports dry-run planning and commits new records individually. The isolated 872-image evaluation catalog contained 15 generated metadata records after the engineering pilot (857 remaining; 48.46 seconds for five new assets including initialization and persistence). The read-only FastAPI endpoints expose stored evidence and provenance without inference or writes. All pilot observations remain unreviewed; there is no automated factual verification or review UI. Applying Alembic migrations is required before using the metadata API with a database that has not yet been upgraded.

See [Visual Metadata](docs/visual_metadata.md), [Quality Controls](docs/vlm_quality_controls.md), [Persistence](docs/visual_metadata_persistence.md), [Incremental Extraction](docs/incremental_visual_metadata.md) and [Read API](docs/visual_metadata_api.md).

## Local LLM and controlled assistant (Phase 3)

The pinned Qwen2.5-0.5B-Instruct adapter supports CPU text inference and strict
typed structured generation. An explicitly enabled local assistant previews
one allowlisted read-only tool call, requires confirmation, and returns bounded
evidence from the existing retrieval and database services. It does not expose
arbitrary executable commands or SQL and does not synthesize free-form answers.

Small CPU engineering checks reported 8/8 schema-valid structured outputs and
7/8 exact reference matches. The guarded router matched 11/12 expected plans
with real Qwen proposals (3/9 raw model proposals exact). All six original live tools
passed on the isolated 872-image evaluation catalog. HTTP validation passed
for confirmation, cancellation and replay protection; the Qwen HTTP fallback
attempt did not complete successfully and returned clarification without
executing a tool. These results do not establish general model accuracy or
production readiness.

See [LLM and agent validation](docs/llm_agent_validation.md) and
[Assistant API](docs/assistant_api.md). The assistant is disabled by default.
Run it only in a trusted, single-user local environment.

## Controlled natural-language database reasoning (Phase 3)

The seventh assistant tool, `catalog_query`, supports English catalog counts,
predicted-scene distributions, aesthetic summaries, bounded rankings and
generated visual metadata coverage. Confirmed plans execute trusted,
parameterized SQLAlchemy SELECT recipes in PostgreSQL read-only transactions.
The language model cannot supply executable SQL or set database/model configuration.

On the isolated 872-image evaluation catalog, eight questions matched
independent reference calculations, both directly and through the confirmed
Assistant API. The focused run passed 140 tests and 95 subtests. The optional
Qwen operation router matched 3/6 authored paraphrases; all three other
proposals resulted in clarification. The synthetic-label test matched 6/6.
These small tests measure bounded engineering behavior, not general
natural-language accuracy.

Examples: "How many landscape images?", "What is the average aesthetic
score?", and "Show the top 3 landscape images by aesthetic score".

See [Controlled catalog queries](docs/catalog_queries.md) for reproduction,
prediction semantics, safety controls and measured limitations.

## Evidence-first document intelligence (Phase 3)

The document workflow indexes a curated set of project Markdown files with
deterministic source coordinates, content hashes and pinned MiniLM embeddings.
Hybrid BM25/dense RRF retrieval returns verified excerpts and source references.
The default mode does not generate an answer. Experimental extractive QA
can return an exact cited span or abstain; it is disabled by default.

On the frozen 140-chunk corpus, hybrid retrieval achieved Hit@5 of 0.8333
on 12 development questions. In a separate 18-question experiment on the
same documents, the reference was retrieved in the top ten for 10/12
answerable questions. The offline full-chunk RoBERTa reader answered only
3/12, all with spans inside the designated anchors, and abstained on all
six unknown controls. Citation and span integrity passed on all 18 cases.
These are small, authored engineering evaluations, not estimates of general
answer accuracy. The deployed optional HTTP reader uses split passages;
the full-chunk results cannot be attributed to it.

See the [Phase 3 evaluation](docs/evaluation/phase3_results.md),
[document corpus](docs/rag_corpus.md), [retrieval](docs/rag_retrieval.md)
and [document API](docs/document_rag_api.md). Current release corpus hashes
differ from those in the reported frozen experiment. Keep the original
evaluation artifacts and rebuild the current documents in a separate
artifact directory.

## Recommendation methodology

The ranking score combines four criteria:

`R = wr × Sr + wa × Sa + wc × Sc + wp × Sp`

- **Sr:** normalized retrieval fusion score.
- **Sa:** normalized overall aesthetic score.
- **Sc:** scene compatibility, using exact or confidence-weighted matching.
- **Sp:** importance-weighted similarity to the user's aesthetic attribute targets.

| Criterion | Standard default | Personalized default |
|---|---:|---:|
| Retrieval | 0.60 | 0.45 |
| Aesthetic | 0.25 | 0.20 |
| Context | 0.15 | 0.15 |
| Preference | 0.00 | 0.20 |

Preference similarity is computed as `sum(pj × (1 − |aj − tj|)) / sum(pj)`, where `aj` is a normalized predicted attribute, `tj` is the user's target, and `pj` is its importance. Targets and importance values lie in [0, 1].

Supported attributes: BalancingElements, ColorHarmony, Content, DoF, Light, MotionBlur, Object, Repetition, RuleOfThirds, Symmetry, and VividColor.

The system normalizes nine signed attributes from their native ranges and preserves the unit ranges of Repetition and Symmetry. Raw predictions remain unchanged in the database. Missing attribute policies (`strict`, `available_only`) and ranking policies (`retrieval_only`, `redistribute`, `exclude`) control incomplete predictions. Effective weights are normalized over the applicable criteria.

Explanations expose criterion scores, effective weights, ranking contributions, rank changes, and attribute-level target similarities. These are mathematical explanations of the ranking function, not causal explanations of human aesthetic perception.

See [Recommendation Engine](docs/recommendation_engine.md) and [User Preference Ranking](docs/user_preference_ranking.md).

## Explainable AI and counterfactual analysis (Phase 4)

The explainability layer implements four complementary methods. They answer different questions and should not be interpreted interchangeably.

| Method | Explanation target | Implemented behavior |
|---|---|---|
| Exact attribution | Why an asset receives its recorded recommendation score | Reconstructs realized criterion and preference contributions, checks missing-data policies and explains pairwise score differences |
| Reference-relative SHAP | Why a score differs from an explicit reference baseline | Enumerates Shapley coalitions exactly for compatible returned candidates; checks completeness, decomposes preferences and probes reference sensitivity |
| Visual LIME | How the specialist IAQA prediction changes near a particular image | Uses SLIC regions, reproducible binary masks, region-mean replacement and weighted ridge regression with the predicted scene fixed |
| Counterfactual analysis | How hypothetical input or policy changes affect returned ranks | Replays ranking under temporary scenarios and finds the first sufficient single-feature change on a normalized 0.001 grid |

SHAP and LIME are implemented locally using the ranking primitives and NumPy; the external Python SHAP and LIME packages are not required. scikit-image provides SLIC segmentation. Visual explanation coefficients describe model responses to perturbations, not causal human aesthetic judgments. Counterfactuals are conditional numerical scenarios, not physical image edits or full-catalog rank guarantees.

### Interactive XAI and live API validation

The Explainable AI workspace reuses the full recorded recommendation response
from the current backend or accepts an explicit JSON upload. It verifies
evidence identity and displays numerical contributions, compatible reference
sets and conditional rank changes. A selected registered asset with a pinned
aesthetic model version can be passed directly from Recommendations or
Aesthetic Intelligence. Changing a displayed LIME target reuses the shared
perturbation predictions; navigation never starts an explanation automatically.

The ranking HTTP validation exercised both recorded recommendation responses
and all four operations, including invalid or tampered evidence. The separate
visual HTTP probe used one registered image with 128 model calls on CPU and
returned all twelve outputs with prediction parity checks and unchanged catalog
counts. Measured elapsed time was 52.68 s. Held-out weighted R² was 0.8210 for
overall score, 0.8047 for ColorHarmony and 0.7268 for Symmetry. These are local
surrogate fidelity measurements for one engineering probe, not original IAQA
accuracy or a representative evaluation.

See the [XAI API contract](docs/xai_api.md) and
[interactive XAI dashboard](docs/xai_dashboard.md) for request bounds,
configuration, navigation and verification.

### Comprehensive XAI evaluation

The numerical benchmark uses the original standard and personalized recommendation responses, each with five returned results. All ten reference-based SHAP explanations and twenty evaluated counterfactual goals passed numerical replay. Counterfactual replay includes eight found solutions, eight unreachable goals, and four already-satisfied goals; unreachable is a valid result, not a failed replay. Score reconstruction and SHAP completeness/order residuals were zero in the recorded captures.

The visual benchmark selects one asset from each of the ten reference scene categories. Of 872 manifest images, 834 have eligible reference scene labels and 38 are excluded from stratified sampling because labels are missing. Each image uses two seeds (42, 43), 128 masks per seed, 96 fit masks and 32 held-out masks. The same real inference matrix supports the overall aesthetic score and all eleven attributes.

| Target | Held-out weighted R² | Weighted MAE | Signed Spearman | Top-k Jaccard | Sign agreement |
|---|---:|---:|---:|---:|---:|
| Overall aesthetic score | 0.8201 | 0.0184 | 0.8329 | 0.6524 | 0.8419 |
| ColorHarmony | 0.8256 | 0.0205 | 0.8483 | 0.6524 | 0.8475 |
| Symmetry | 0.8315 | 0.0014 | 0.8758 | 0.7762 | 0.9089 |

Mean deletion and insertion advantages over random region ordering were positive for these three outputs. Native output scales differ, so the magnitude of MAE and AUC effects must not be used to rank different attributes directly.

CPU evaluation completed all ten images without execution errors in 1,152.55 seconds using four threads. It recorded 2,871 actual IAQA calls, 1,489 cache hits (34.15% of prediction requests), mean model-call latency of 398.40 ms and approximately 735.66 MiB maximum sampled process RSS. These are local engineering measurements, not serving benchmarks or exact instrumented peak memory.

![Local XAI fidelity by target](docs/evaluation/xai/fidelity.png)

See [all twelve outputs, scene-level figures and measured limitations](docs/evaluation/xai/report.md), [XAI evaluation protocol](docs/xai_evaluation.md), and [offline reporting](docs/xai_reporting.md). The ten-image benchmark is a small stratified engineering check, not an estimate of population-level reliability or human explanation quality; held-out R² measures the local surrogate, not original IAQA accuracy.

## Evaluation and performance

The following early component experiments use the original small development library. The comprehensive evaluation on the content-safe 872-image subset is reported separately below.

### Controlled personalization evaluation

Five text queries and three attribute groups were evaluated with opposing preference targets while holding ranking weights fixed (retrieval 0.45, aesthetic 0.20, context 0, preference 0.35).

| Metric | Result |
|---|---:|
| Controlled experiments | 15 |
| Recommendation requests | 30 |
| Directionally consistent experiments (including ties) | 15/15 |
| Changed ordered Top-5 rankings | 14/15 |
| Mean normalized attribute difference | +0.1903 |
| Mean Top-5 overlap | 40% |

Mean attribute differences: Content/Object +0.4150, Color +0.1477, Composition +0.0082. One composition experiment produced identical Top-5 rankings. These results demonstrate sensitivity to explicit preferences, not improved human satisfaction or semantic relevance.

### Personalized recommendation benchmark

Warm sequential engine measurements on an Intel Core i7-1165G7 CPU with 20 indexed assets and stored aesthetic predictions. The benchmark includes 1,800 measured requests across six workloads and three CPU thread configurations, plus 90 warmup requests. Four threads achieved the lowest mean latency across all six workloads.

| Modality | Standard mean | Personalized mean | Personalized P95 | Additional latency |
|---|---:|---:|---:|---:|
| Text | 15.06 ms | 18.31 ms | 21.06 ms | 3.25 ms |
| Indexed image | 3.31 ms | 6.15 ms | 8.04 ms | 2.84 ms |
| Hybrid | 16.28 ms | 20.40 ms | 22.38 ms | 4.12 ms |

Hybrid personalized reranking averaged 1.14 ms. Peak sampled process RSS was 583.6 MiB in the four-thread run. Most additional hybrid latency came from metadata loading. The maximum hybrid personalized latency in that run was approximately 131 ms.

### Context-aware recommendation API benchmark

This earlier benchmark measures the standard recommendation API, including HTTP overhead, using 20 indexed assets and a single API worker.

| Metric | Result |
|---|---:|
| Measured HTTP requests | 12,000 |
| Request success rate | 100% |
| Repeated ordered ranking stability | 100% |
| Indexed-image mean HTTP latency | 5.74 ms |
| Text mean HTTP latency | 20.65 ms |
| Hybrid mean HTTP latency | 23.30 ms |
| Maximum observed indexed throughput | 256.76 requests/s |
| Maximum observed text throughput | 52.62 requests/s |
| Maximum observed hybrid throughput | 49.00 requests/s |
| Maximum sampled server RSS | 637.44 MiB |

Mean HTTP latencies use four threads; maximum throughput values use workload-specific thread and concurrency configurations. See [Recommendation API Benchmark](docs/recommendation_api_benchmark.md).

### Hybrid retrieval benchmark

The hybrid retrieval API benchmark measured 1,200 warm requests across three CPU thread configurations. Selected four-thread results:

| Scenario | Mean HTTP latency |
|---|---:|
| Indexed visual | 2.70 ms |
| Text-only | 15.58 ms |
| Indexed hybrid | 18.18 ms |
| Uploaded hybrid | 99.81 ms |
| Filtered uploaded hybrid | 103.23 ms |

These are local development benchmarks, not production-scale capacity estimates or service-level guarantees. The personalized engine benchmark excludes HTTP overhead, concurrent workloads, cold starts, and separate stored-profile lookup measurements.

## Recommendation System Evaluation

The recommendation system has been systematically evaluated on a content-safe subset of 872 AADB images using 80 benchmark queries and six synthetic user preference profiles.

### Key Results

| Metric | Result |
|---|---:|
| Overall aesthetic prediction SRCC | 0.7067 |
| Scene classification accuracy | 82.25% |
| Context-aware NDCG@5 | 0.8155 |
| Personalized mean NDCG@5 | 0.8168 |
| Mean reference aesthetic score improvement from aesthetic reranking (M4 vs M3, top 5) | +10.6% |
| Relative NDCG@5 improvement from context-aware reranking (M5 vs M4) | +19.5% |
| Personalized mean warm latency | 85.62 ms |
| Benchmark ranking consistency | 300/300 |

The evaluation includes controlled retrieval comparisons, component-level ablation studies, synthetic preference analysis, exploratory scene-cluster bootstrap intervals, and computational performance benchmarking.

![Recommendation evaluation results](docs/evaluation/ranking_quality.png)

- [Evaluation methodology and reproducibility](docs/recommendation_evaluation.md)
- [Detailed quantitative results and charts](docs/evaluation/results.md)

These results use scene-based relevance proxies and synthetic preference profiles rather than human user-study judgments. Latency measurements represent warm, serial, in-process requests on pre-indexed assets.

## Technology stack

| Category | Implemented technologies |
|---|---|
| Language | Python 3.11+ |
| Computer vision | PyTorch, Torchvision, DINOv2, CLIP, timm, Albumentations, OpenCV, Pillow |
| Foundation model integration | Hugging Face Transformers |
| Numerical computing and evaluation | NumPy, SciPy, scikit-learn, Pandas, Matplotlib |
| Explainable AI | Exact additive and Shapley attribution, weighted ridge LIME, scikit-image SLIC, deterministic ranking replay |
| Vector database | Qdrant |
| Relational database | PostgreSQL, SQLAlchemy, Psycopg, Alembic |
| Validation and configuration | Pydantic, Pydantic Settings |
| Backend | FastAPI, Uvicorn, Swagger UI |
| Frontend | Streamlit, Requests |
| Testing and benchmarking | Pytest, HTTPX, Psutil |
| Engineering and deployment foundation | Git, GitHub Actions, Ruff, Dependabot, Docker |

## Getting started

### Requirements

- Python 3.11 or newer (CI uses Python 3.11).
- Git.
- PostgreSQL for structured metadata, aesthetic prediction persistence, and recommendation profiles.
- Internet access for the initial download of pretrained foundation models.
- Optional research checkpoints for aesthetic inference.
- Docker is optional for local development.

### Installation

```bash
git clone https://github.com/Maedeh-Daryanavard/visual-asset-intelligence.git
cd visual-asset-intelligence
```

Create and activate a virtual environment on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For the minimal API and development tools:

```bash
python -m pip install -e ".[dev]"
```

For the full CPU retrieval, database, and dashboard workflow:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,vision,retrieval,database,dashboard]"
```

For optional research-model inference, additionally install:

```bash
python -m pip install -e ".[iaqa]"
```

For offline XAI and evaluation (install the local vision/IAQA dependencies above for live visual LIME):

```bash
python -m pip install -e ".[xai,evaluation]"
python -m pip check
```

Exact ranking attribution, SHAP and what-if replay do not load model checkpoints or connect to a database. Visual LIME requires the existing IAQA and scene checkpoints and verified local images, not additional explanation-model weights.

### Database configuration

1. Install PostgreSQL and create a dedicated database and application user.
2. Copy `.env.example` to `.env` and configure the local database credentials.
3. Apply migrations:

```bash
python -m alembic upgrade head
```

Qdrant runs in persistent local mode. Only one process should access its storage directory at a time. Stop the API before running standalone indexing, search, or engine benchmark commands that open the same local Qdrant storage.

### Prepare image assets

Place images in `data/raw/images/`, then run:

```bash
python scripts/ingest_images.py
python scripts/extract_embeddings.py --batch-size 4
python scripts/index_embeddings.py
python scripts/sync_metadata.py
python scripts/extract_clip_embeddings.py --threads 8 --batch-size 4
python scripts/index_clip_embeddings.py
python scripts/sync_clip_metadata.py
```

Generated metadata and embeddings are stored under `outputs/`. Datasets, local databases, generated outputs, credentials, and research checkpoints should not be committed.

### Optional aesthetic prediction setup

Obtain the research checkpoints separately and place them in the paths configured in `.env`. Set `VAI_IAQA_ENABLED=true` to enable aesthetic inference through the API. The service is disabled by default when not configured.

Populate stored predictions before running aesthetic-aware recommendations:

```bash
python -m scripts.predict_aesthetics --threads 4 --limit 20
```

Adjust the limit to your dataset. Recommendation requests require the exact aesthetic model version associated with the stored predictions. The CLI can derive the version from the configured checkpoint or accept an explicit `--model-version`.

See [IAQA Model Card](docs/iaqa_model_card.md) and [Research Reproducibility](docs/iaqa_reproducibility.md).

### Reproducible Dataset Management

- Centralised dataset storage and manifest-based selection.
- Deterministic random and scene-stratified sampling.
- SHA-256 deduplication and cross-split leakage detection.
- Scene annotation provenance and integrity verification.
- Audited 9,958 images and established an exact-content-disjoint evaluation subset of 872 images.
- Validated through 45 automated dataset management tests.

See [Dataset Management](docs/dataset_management.md) for implementation details and reproducibility instructions.

### Reproducible Incremental Evaluation Pipeline

The platform includes a manifest-driven evaluation pipeline with content-addressed embedding caching, model fingerprinting, incremental feature extraction, isolated evaluation storage, and cross-storage integrity validation.

**Validated results on 872 AADB images:**

| Metric | Result |
|---|---:|
| Evaluation assets | 872 |
| Multimodal embeddings | 1,744 |
| Aesthetic predictions | 872 |
| Attribute predictions | 9,592 |
| Reused embedding vectors | 200 |
| Reused IAQA predictions | 100 |
| Failed predictions | 0 |
| Prediction coverage | 100% |
| Incremental CPU pipeline runtime | 483.19 s |

The evaluation pipeline successfully expanded the pilot dataset from 100 to 872 images without repeating previously completed feature extraction and aesthetic inference.

See [Incremental Evaluation Pipeline](docs/incremental_evaluation_pipeline.md) for architecture, execution instructions, performance results, and limitations.

### Run the API and dashboard

```bash
python -m uvicorn visual_asset_intelligence.main:app --host 127.0.0.1 --port 8000
```

API: <http://127.0.0.1:8000> · Swagger UI: <http://127.0.0.1:8000/docs>

In a separate terminal:

```bash
python -m streamlit run frontend/app.py
```

Dashboard: <http://localhost:8501> (or the port printed by Streamlit).

To browse the prepared evaluation library instead of the default development library, stop the API and set both storage overrides before restarting it from the repository root:

```powershell
$env:VAI_DB_NAME = "visual_asset_intelligence_evaluation"
$env:VAI_VECTOR_STORAGE = "outputs/evaluation/vector_store"
python -m uvicorn visual_asset_intelligence.main:app --host 127.0.0.1 --port 8000
```

Use the [dashboard guide](docs/dashboard.md) for the verification and cleanup steps. The evaluation database and Qdrant collections must already be prepared. Local image files alone do not automatically register assets or generate embeddings.

### Enable interactive XAI

Ranking explanations require a complete captured recommendation response,
not online model inference. For catalog-backed visual LIME, install the
existing vision, IAQA, database and XAI extras, prepare the registered images
and pinned checkpoints, and enable the visual service explicitly in the
backend terminal before starting a single-worker API:

```powershell
$env:VAI_XAI_VISUAL_ENABLED = "1"
$env:VAI_IAQA_ENABLED = "1"
$env:VAI_IAQA_DEVICE = "cpu"
$env:VAI_IAQA_THREADS = "4"
$env:HF_HUB_OFFLINE = "1"
python -m uvicorn visual_asset_intelligence.main:app --host 127.0.0.1 --port 8000 --workers 1
```

With the prepared evaluation library, also set the database and vector-storage
overrides above and the existing local Hugging Face cache variables. Visual
LIME is disabled by default; enabling it does not enable AI Assistant or
document QA. See the [XAI dashboard guide](docs/xai_dashboard.md).

### Enable the AI Assistant and document search

For the isolated evaluation catalog, use the CPU-local configuration in
[Assistant dashboard](docs/assistant_dashboard.md). Prepare the current
release document corpus and index in `outputs/evaluation/rag_v040` as
described in [Document corpus](docs/rag_corpus.md), then start the backend
and dashboard from the repository root. Generation, assistant routing
and document intelligence are opt-in. The recommended assistant mode is
rules-only routing, with experimental question answering disabled.
Stop the backend before running standalone index operations.

## Usage examples

The following CLI examples assume that the required vectors and metadata have been indexed. Replace the sample image paths with your own local assets. Stop the API before running commands that open Qdrant directly.

### Visual and semantic retrieval

```bash
python scripts/search_images.py --image data/raw/images/1042.jpg --top-k 5
python scripts/search_by_text.py --query "A beautiful mountain landscape" --top-k 5
```

### Hybrid retrieval

```bash
python scripts/search_hybrid.py --image data/raw/images/1042.jpg --query "A beautiful mountain landscape" --visual-weight 0.5 --semantic-weight 0.5 --top-k 5
```

Uploaded-image hybrid search:

```bash
python scripts/search_uploaded_hybrid.py --image data/queries/modified_1042.png --query "A beautiful mountain landscape" --top-k 5
```

Metadata-filtered search:

```bash
python scripts/search_hybrid.py --query "A beautiful mountain landscape" --orientation square --image-format JPEG --min-width 200 --top-k 5
```

### Context-aware recommendation

```bash
python -m scripts.recommend_images --query "A beautiful mountain landscape" --target-scene landscape --top-k 5 --candidate-k 20 --explain
```

### Personalized recommendation

Create a local JSON file named `outputs/color_profile.json`:

```json
{
  "name": "Color-focused photographer",
  "preferences": [
    {"attribute_name": "ColorHarmony", "target": 1.0, "importance": 1.0},
    {"attribute_name": "VividColor", "target": 1.0, "importance": 0.8}
  ]
}
```

Run an inline-profile recommendation:

```bash
python -m scripts.recommend_images --query "A beautiful mountain landscape" --target-scene landscape --profile-json outputs/color_profile.json --explain
```

Alternatively, create a profile using `POST /profiles`, then use its returned UUID:

```bash
python -m scripts.recommend_images --query "A beautiful mountain landscape" --profile-id PROFILE_UUID --explain
```

Replace `PROFILE_UUID` with the actual stored profile ID. The profile endpoints are intended for trusted local development; authentication and ownership enforcement are not implemented.

### Offline explainability workflows

With the original complete standard and personalized recommendation responses and the verified local evaluation manifest already prepared:

```powershell
python -m scripts.evaluate_ranking_xai `
    --input outputs/evaluation/xai/standard_response.json outputs/evaluation/xai/personalized_response.json `
    --output outputs/evaluation/xai/ranking_xai_evaluation.json

python -m scripts.evaluate_visual_xai `
    --manifest data/manifests/test_content_safe_872.json `
    --scene-limit 10 `
    --selection-seed 42 `
    --seeds 42 43 `
    --samples 128 `
    --curve-steps 4 `
    --random-repeats 2 `
    --threads 4 `
    --output-dir outputs/evaluation/xai/visual_full

python -m scripts.report_xai_evaluation `
    --ranking-report outputs/evaluation/xai/ranking_xai_evaluation.json `
    --visual-report outputs/evaluation/xai/visual_full/report.json `
    --output-dir outputs/evaluation/xai/final_report
```

Choose new output directories for each visual or reporting run. Use the same NumPy environment for exact seeded mask replay. A smaller three-scene pilot can be reproduced using the same parameters and `--scene-limit 3`; it is a subset of the full run, not independent validation. Follow the [XAI architecture](docs/xai_architecture.md), [SHAP](docs/xai_shap.md), [visual LIME](docs/xai_visual_lime.md), [counterfactual CLI](docs/xai_counterfactual.md), [evaluation protocol](docs/xai_evaluation.md), and [reporting guide](docs/xai_reporting.md) for complete preparation and individual explanation commands.

## REST API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Health check |
| GET | `/assets` | Paginated read-only metadata with filename, format and orientation filters |
| GET | `/assets/{asset_id}` | Public asset metadata (no server-local file path) |
| GET | `/docs` | Interactive API documentation |
| GET | `/retrieval/stats` | Visual vector statistics |
| POST | `/retrieval/search` | Indexed visual search |
| POST | `/retrieval/search-by-image` | Uploaded-image search |
| GET | `/retrieval/thumbnail/{asset_id}` | Local image thumbnail |
| GET | `/retrieval/semantic-stats` | Semantic retrieval statistics |
| POST | `/retrieval/search-by-text` | Natural-language retrieval |
| GET | `/retrieval/hybrid-stats` | Hybrid retrieval statistics |
| POST | `/retrieval/search-hybrid` | Indexed hybrid retrieval |
| POST | `/retrieval/search-hybrid-by-image` | Uploaded hybrid retrieval |
| GET | `/aesthetics/model-info` | Aesthetic model configuration |
| POST | `/aesthetics/predict` | Analyze uploaded image |
| POST | `/aesthetics/predict/{asset_id}` | Analyze registered asset |
| GET | `/aesthetics/results/{asset_id}` | Retrieve stored prediction |
| GET | `/aesthetics/stats` | Prediction statistics |
| POST | `/recommendation/recommend` | Standard or personalized recommendations |
| GET | `/recommendation/stats` | Recommendation coverage and statistics |
| GET | `/recommendation/config` | Supported ranking configuration |
| GET | `/generation/config` | Generation provider registration status (no inference) |
| GET | `/visual-metadata` | Paginated generated visual observations |
| GET | `/visual-metadata/assets/{asset_id}` | Generated observations for an existing asset |
| GET | `/visual-metadata/records/{prediction_id}` | Stored observation evidence and bounded provenance |
| GET | `/assistant/config` | Local assistant status and limits |
| POST | `/assistant/plan` | Preview a guarded tool call |
| POST | `/assistant/execute` | Execute a confirmed server-stored plan once |
| POST | `/assistant/cancel` | Cancel a pending confirmation |
| GET | `/rag/config` | Document intelligence configuration and mode flags |
| POST | `/rag/query` | Verified source search or explicitly enabled experimental QA |
| GET | `/xai/config` | Ranking operations and opt-in visual availability |
| POST | `/xai/ranking/attribution` | Audited realized contributions and pairwise differences |
| POST | `/xai/ranking/shap` | Reference-relative exact Shapley values |
| POST | `/xai/ranking/what-if` | Conditional replay of the returned candidate set |
| POST | `/xai/ranking/counterfactual` | Bounded one-feature rank goal |
| POST | `/xai/visual/lime` | Opt-in fixed-scene LIME for one registered prediction |
| POST | `/profiles` | Create preference profile |
| GET | `/profiles` | List profiles with pagination |
| GET | `/profiles/{profile_id}` | Retrieve profile |
| PUT | `/profiles/{profile_id}` | Replace profile |
| DELETE | `/profiles/{profile_id}` | Delete profile |

Optional endpoints depend on installed dependencies and local configuration. Consult Swagger UI for request schemas and available routes. The XAI routes are read-only and have separate request, resource and evidence bounds; visual inference is explicitly opt-in.

## Testing and reproducibility

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Real PostgreSQL integration tests require a dedicated test database, applied migrations, and `VAI_RUN_DB_TESTS=1`. Never point database integration tests at the application database.

The earlier targeted recommendation/API/CLI regression suite passed 265 tests. Real HTTP validation passed all 25 reported profile and recommendation checks, including inline/stored equivalence, invalid inputs, missing profiles, legacy ranking compatibility, and temporary profile cleanup.

Selected evaluation commands (with the corresponding local benchmark assets and predictions prepared):

```bash
python benchmarks/evaluate_retrieval.py --top-k 5 --num-queries 20
python -m scripts.evaluate_preference_effect
python -m benchmarks.benchmark_personalization --threads 4 --repeats 100 --warmup 5
```

For real HTTP validation, start the API first and run:

```bash
python -m scripts.validate_profile_api
python -m scripts.validate_personalized_api
```

The earlier personalization evaluation scripts use the local 20-image benchmark and its recorded model version. Adapt these constants for other datasets or checkpoints. For the comprehensive evaluation, follow [the evaluation protocol](docs/recommendation_evaluation.md).

Dashboard tests cover payload contracts, HTTP client failure handling, asset metadata API contracts, vector storage selection, aggregate evaluation data, offline Streamlit smoke tests, XAI result identity and explicit execution, and backend-bound cross-page selection. These tests do not require local datasets or research checkpoints.

The XAI regression suite validates ranking reconstruction, nested preference attribution, reference-based SHAP, counterfactual grid boundaries, region masks, synthetic local fidelity, stability and offline evidence reporting. Install the evaluation/XAI extras for optional numerical and plotting tests. The automated test fixtures need no actual research checkpoints or dataset downloads.

```powershell
python -m pytest tests/test_xai_attribution.py tests/test_xai_shap.py tests/test_xai_visual_lime.py tests/test_xai_counterfactual.py tests/test_xai_evaluation.py tests/test_xai_visual_evaluation.py tests/test_xai_reporting.py -q
```

The XAI HTTP and interactive dashboard tests use synthetic evidence, fake local
predictors and mocked transport. They exercise configuration, numerical parity,
bounded previews, rejected manipulated evidence, stale-result handling and
cross-page selection without loading research checkpoints.

```powershell
python -m pytest tests/test_xai_api.py tests/test_xai_visual_api.py tests/test_xai_dashboard.py tests/test_xai_navigation.py -q
```

Actual-model engineering results are recorded separately in the [XAI evaluation report](docs/evaluation/xai/report.md); operational success and synthetic test coverage do not establish explanation accuracy.

## Continuous integration and containerization

GitHub Actions runs Linux-based code quality checks, automated tests, optional dependency integration tests, PostgreSQL integration tests, evaluation and XAI reproducibility tests, Docker builds, and API container smoke tests. Dependabot manages dependency update proposals. The evaluation job runs the XAI regression suite with the optional evaluation and XAI dependencies, without research data or model checkpoints. The dashboard dependency job explicitly exercises the XAI HTTP and Streamlit contracts using model-free fixtures.

The Dockerfile provides a reproducible base API container. Local Docker Desktop is not required.

```bash
docker build -t visual-asset-intelligence:dev .
docker run --name vai-api -d -p 127.0.0.1:8000:8000 visual-asset-intelligence:dev
```

Open <http://localhost:8000/docs>. Stop and remove the container when finished:

```bash
docker stop vai-api
docker rm vai-api
```

The base container smoke test does not constitute a full deployment of the optional model, database, and dashboard services.

## Documentation

| Document | Scope |
|---|---|
| [IAQA Model Card](docs/iaqa_model_card.md) | Research model and prediction architecture |
| [Research Reproducibility](docs/iaqa_reproducibility.md) | Checkpoints and inference reproducibility |
| [Hybrid Retrieval Architecture](docs/hybrid_retrieval.md) | Multimodal search and rank fusion |
| [Recommendation Engine](docs/recommendation_engine.md) | Context-aware ranking and missing-data policies |
| [Recommendation CLI](docs/recommendation_cli.md) | Recommendation command-line usage |
| [Recommendation Testing](docs/recommendation_testing.md) | Unit, integration, API, database and concurrency tests |
| [Recommendation API Benchmark](docs/recommendation_api_benchmark.md) | HTTP latency, throughput, memory and cold starts |
| [User Preference Ranking](docs/user_preference_ranking.md) | Personalization, explanations and controlled evaluation |
| [Performance Benchmarks](docs/benchmarks.md) | Retrieval and model performance experiments |
| [Dataset Management](docs/dataset_management.md) | Dataset integrity and reproducible manifests |
| [Incremental Evaluation Pipeline](docs/incremental_evaluation_pipeline.md) | Isolated processing and caching |
| [Recommendation Evaluation](docs/recommendation_evaluation.md) | Comparative protocol and reproducibility |
| [Evaluation Results](docs/evaluation/results.md) | Published aggregate results and plots |
| [Dashboard](docs/dashboard.md) | Interactive workspace, configuration and limitations |
| [Generation Architecture](docs/generation_architecture.md) | Provider contracts, resource limits and offline mock validation |
| [Local SmolVLM CPU Pilot](docs/smolvlm_cpu_pilot.md) | Pinned local inference and resource measurements |
| [Visual Metadata](docs/visual_metadata.md) | Caption and structured observation extraction |
| [VLM Quality Controls](docs/vlm_quality_controls.md) | Controlled validation comparison and limitations |
| [Visual Metadata Persistence](docs/visual_metadata_persistence.md) | Version identity, provenance and idempotent imports |
| [Incremental Visual Metadata](docs/incremental_visual_metadata.md) | Coverage-aware planning and resumable extraction |
| [Visual Metadata API](docs/visual_metadata_api.md) | Read-only access to generated evidence |
| [Local LLM Pilot](docs/local_llm_pilot.md) | Pinned Qwen CPU inference |
| [LLM Output Diagnostics](docs/llm_output_diagnostics.md) | JSON format versus semantic correctness |
| [Typed Structured Generation](docs/typed_structured_generation.md) | Strict schema validation |
| [Agent Tool Registry](docs/agent_tool_registry.md) | Static tool allowlist and validated arguments |
| [Agent Orchestration](docs/agent_orchestration.md) | Guarded planning and routing |
| [Live Agent Tools](docs/agent_live_tools.md) | Bounded read-only evidence |
| [Assistant API](docs/assistant_api.md) | Confirmation lifecycle and local runtime |
| [LLM and Agent Validation](docs/llm_agent_validation.md) | Measured results, limitations and reproducibility |
| [Controlled catalog queries](docs/catalog_queries.md) | Natural-language database operations and read-only SQL |
| [Document corpus](docs/rag_corpus.md) | Allow-listed ingestion, chunk identity and release corpus preparation |
| [Document retrieval](docs/rag_retrieval.md) | Lexical, dense and hybrid document search |
| [Document answers](docs/document_answers.md) | Reader experiments and abstention |
| [Document RAG API](docs/document_rag_api.md) | Verified source search and opt-in experimental QA |
| [AI Assistant dashboard](docs/assistant_dashboard.md) | Local multimodal UI and confirmation lifecycle |
| [Dashboard visual refresh](docs/dashboard_redesign.md) | Shared theme and design validation |
| [Phase 3 evaluation](docs/evaluation/phase3_results.md) | Consolidated measured results, provenance and limitations |
| [XAI architecture](docs/xai_architecture.md) | Foundational exact ranking and preference attribution, evidence contract and original design |
| [Reference-relative SHAP](docs/xai_shap.md) | Exact Shapley values, reference comparability and nested preference decomposition |
| [Visual LIME](docs/xai_visual_lime.md) | Fixed-scene model attribution, SLIC mask sampling and CPU-local evidence |
| [Counterfactual ranking](docs/xai_counterfactual.md) | What-if simulation, replay and bounded rank goals |
| [XAI evaluation protocol](docs/xai_evaluation.md) | Numerical verification, stratified fidelity, stability and perturbation experiments |
| [XAI reporting guide](docs/xai_reporting.md) | Offline evidence replay and aggregate publication |
| [Explainable AI API](docs/xai_api.md) | Bounded ranking and opt-in registered-asset visual explanation contracts |
| [Interactive XAI dashboard](docs/xai_dashboard.md) | Attribution, SHAP, scenarios, visual fidelity and cross-page navigation |
| [Phase 4 XAI evaluation results](docs/evaluation/xai/report.md) | Verified numerical, visual and computational benchmark results |
| [v0.4.0 release validation](docs/xai_release.md) | Evidence replay, regression tests, local smoke tests and release procedure |

## Development roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Software engineering foundation | Completed |
| 1 | Visual retrieval MVP | Completed - v0.1.0 |
| 2 | Multimodal intelligence and recommendation | Completed - v0.2.0 |
| 3 | VLM metadata, LLM tool routing, SQL reasoning and document RAG | Completed and locally evaluated - v0.3.0 |
| 4 | Advanced explainability, SHAP, LIME and counterfactual analysis | Implemented and locally evaluated - v0.4.0 (see release validation) |
| 5 | MLflow, efficient hybrid ANN–SNN serving, model monitoring and version management | Planned |
| 6 | Full containerized deployment and Microsoft Azure integration | Planned |

### Phase 2 checklist

- [x] PostgreSQL integration
- [x] Relational database design
- [x] SQLAlchemy ORM
- [x] Alembic migrations
- [x] PostgreSQL–Qdrant metadata synchronization
- [x] Scene-aware IAQA model integration
- [x] Overall aesthetic score prediction
- [x] Aesthetic attribute prediction
- [x] Scene classification
- [x] CLIP multimodal embeddings
- [x] Text-to-image retrieval
- [x] Hybrid multimodal retrieval
- [x] Context-aware recommendation
- [x] User preference-based ranking (implemented and locally validated)
- [x] Comprehensive recommendation evaluation
- [x] Multimodal and personalized recommendation dashboard extension
- [x] Release v0.2.0

Phase 2 functional components and evaluation workflows are implemented and released in v0.2.0.

### Phase 3 checklist

- [x] Provider-neutral multimodal generation architecture
- [x] CPU-first local VLM adapter and exploratory model comparison
- [x] Versioned visual metadata persistence, incremental extraction and read API
- [x] Real local LLM adapter and controlled tool routing
- [x] Confirmation-based read-only assistant API
- [x] Controlled read-only SQL reasoning
- [x] Deterministic document ingestion, chunking and versioned vector indexing
- [x] Evidence-first document retrieval with exact source references
- [x] Opt-in experimental extractive QA and abstention assessment
- [x] Conversational multimodal assistant dashboard and shared visual theme
- [x] Consolidated Phase 3 evaluation on recorded local experiments
- [x] Release v0.3.0

Phase 3 is complete and released in v0.3.0. Experimental QA remains opt-in and its measured limitations are documented.

### Phase 4 checklist

- [x] Explainable AI architecture and explanation provenance (#85)
- [x] Faithful ranking and preference attribution (#86)
- [x] Reference-relative SHAP and sensitivity analysis (#87)
- [x] Visual LIME for the scene-aware IAQA model (#88)
- [x] Counterfactual and what-if ranking analysis (#89)
- [x] Comprehensive XAI evaluation and aggregate reporting (#90; implemented and locally evaluated)
- [x] Explainability REST API and interactive XAI dashboard (#91; implemented and locally validated)

The checked items represent implemented and locally validated functionality. Issue #92 tracks the final validation, documentation and publication of v0.4.0; see the [release checklist](docs/xai_release.md). Published releases and issue status are recorded on GitHub.

## Current limitations

- The comprehensive evaluation uses 872 content-safe AADB images, 834 scene references and 80 benchmark queries. Scene-level relevance proxies and six synthetic profiles do not establish human preference satisfaction; broader datasets and human-annotated evaluation remain necessary.
- Recommendation uses explicit preferences, not learned user behavior or collaborative filtering.
- Aesthetic predictions are model estimates, not ground-truth user judgments.
- Local Qdrant storage is intended for single-process access; production-scale deployment has not been validated.
- Research checkpoints and datasets are not bundled.
- Uploaded-image recommendation, profile authentication, and ownership enforcement are not implemented. Run the API and dashboard in a trusted local environment; do not expose them publicly without access control.
- Removing source images does not automatically remove their database metadata or embeddings. Keep PostgreSQL, Qdrant and source files consistent. Dashboard analytics show the published benchmark, not live quality measurements.
- Generated VLM observations are unreviewed, can be incorrect or truncated, and cover only the local engineering pilot. They do not replace dedicated scene and aesthetic predictions; no human-annotated caption/object accuracy assessment is established.
- Small local LLMs can produce schema-valid but incorrect values or unsupported prose. Rules and clarification protect tool execution; they do not prove semantic correctness. The HTTP fallback was not validated for successful inference in the recorded run.
- The assistant is local and single-user, not authenticated or suitable for public deployment. Unrestricted text-to-SQL is intentionally unsupported. Document search is supported, but experimental extractive QA answers few of the authored questions and defaults to off. General free-form answer synthesis, adaptive ANN–SNN serving and cloud deployment remain future capabilities.
- Advanced XAI is available via offline CLI workflows, bounded REST APIs and a local dashboard. Ranking API evidence is client supplied and numerically audited, not authenticated. Visual LIME requires a matching stored prediction, unchanged source image and pinned checkpoint. Exact ranking and SHAP explanations depend on the recorded returned-candidate set and applicable criterion/reference policy. Counterfactual rank changes are conditional grid simulations, not full-catalog or feasible physical image-edit guarantees.
- Visual LIME fixes the original predicted scene and uses local image perturbations. Explanations depend on segmentation, baseline, seeds and model checkpoint. The ten-scene benchmark uses one eligible image per reference scene, two seeds and two random ordering controls; it excludes 38 unlabeled manifest images and is not representative of the whole dataset. Positive perturbation advantages do not establish causal feature importance or human agreement.
- Local reports and evidence checks validate captured computations, not the authenticity of arbitrary source data or an independent re-run of model inference. The aggregate reporting command reads saved model scores rather than running the IAQA network again.

## Author

**Maedeh Daryanavard Chounchenani**

AI Researcher | Computer Vision | Machine Learning | Applied AI

## License

The source code is licensed under the MIT License. See [LICENSE](LICENSE).

Third-party models, datasets, and external resources remain subject to their respective licenses and usage restrictions.
