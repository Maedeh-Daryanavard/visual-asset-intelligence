## [0.4.0] — Explainable AI & Counterfactual Analysis

### Added

- Exact additive ranking and nested preference attribution with evidence provenance.
- Exact reference-relative SHAP and compatible empirical reference analysis.
- Fixed-scene visual LIME for overall aesthetic score and eleven attributes.
- Conditional what-if reranking and bounded single-feature counterfactual search.
- Numerical and visual explanation evaluation, reproducible aggregate reports,
  held-out surrogate fidelity, signed stability and perturbation controls.
- Bounded read-only XAI HTTP routes and opt-in registered-prediction visual LIME
  with original-score parity and shared IAQA inference locking.
- Interactive Explainable AI dashboard, including explicit execution and
  cross-page selection from recommendations and stored aesthetic predictions.

### Evaluation highlights

- Two captured ranking responses: zero maximum score-reconstruction and SHAP
  completeness residuals; 10/10 SHAP targets and 20/20 counterfactual goals
  passed numerical replay (8 found, 8 unreachable, 4 already satisfied).
- Ten-scene visual benchmark: 10/10 images completed, 2,871 actual CPU model
  calls, 1,489 cache hits, 1,152.55 s total, 735.66 MiB sampled maximum RSS.
- Mean held-out weighted R²: 0.8201 overall, 0.8256 ColorHarmony and
  0.8315 Symmetry; mean signed Spearman: 0.8329, 0.8483 and 0.8758.
- Separate local visual HTTP probe: 128 shared model calls, all twelve original
  score parity checks, unchanged catalog counts and 52.68 s elapsed.

These are captured local engineering results, not estimates of population-level
accuracy or causal/human explanation quality. The ranking analyses cover only
the returned candidates; the visual evaluation uses one image per reference
scene. Visual LIME and experimental document QA remain opt-in. The application
is intended for a trusted local environment, not public multi-user deployment.

### Changed

- Package and API version target 0.4.0.
- Current document artifact default is `outputs/evaluation/rag_v040`.
  Rebuild after the documentation changes without modifying prior experiment
  artifacts; the original twelve-source allowlist is unchanged.
- See [XAI evaluation](docs/evaluation/xai/report.md),
  [API](docs/xai_api.md), [dashboard](docs/xai_dashboard.md) and
  [release validation](docs/xai_release.md).

## [0.3.0] — Local Multimodal AI Assistant

### Added

- Provider-neutral generation configuration, pinned local SmolVLM and Qwen adapters.
- Versioned generated visual metadata, incremental extraction, idempotent imports and read-only evidence APIs.
- Strict typed generation and guarded single-tool orchestration with server-owned confirmation, cancellation and replay protection.
- Bounded natural-language catalog queries through parameterized read-only SQL.
- Deterministic document ingestion, pinned MiniLM embeddings and hybrid BM25/dense search with source citations.
- Explicitly experimental extractive question answering with abstention.
- Conversational multimodal assistant and shared dark navy dashboard design.

### Evaluation highlights

- Paired ten-image VLM validation: 500M matched six scene references, versus one for 256M; 15 evaluation assets have unreviewed generated observations.
- Typed Qwen new questions: 4/4 schema accepted, 3/4 exact.
- Guarded Qwen plans: 11/12 matched expected plans; raw proposals 3/9 exact.
- Eight controlled catalog queries matched the reference through HTTP in rules mode.
- Frozen document corpus: hybrid Hit@5 0.8333 on 12 development questions.
- Fresh questions on the same corpus: 10/12 answerable references retrieved at ten, 3/12 answered by the offline full-chunk reader, 6/6 unknown controls abstained, 18/18 structural citation checks passed.

The counts are small authored local experiments, not general model accuracy.
Default document mode returns sources rather than generated answers.
Experimental HTTP QA uses split passages and is disabled by default.
Rules-only routing is recommended; the recorded HTTP Qwen fallback
safely failed to infer. This is a trusted local single-user release,
not an authenticated production service.

See [Phase 3 evaluation](docs/evaluation/phase3_results.md) for details.
Rebuild the release documentation index in a new
`outputs/evaluation/rag_v030` directory and retain the original experiment
artifacts unchanged.

## [0.2.0] — Context-Aware Visual Intelligence

### Added

- PostgreSQL metadata management and Alembic migrations.
- DINOv2 and CLIP multimodal retrieval.
- Hybrid search with weighted reciprocal rank fusion.
- Scene-aware aesthetic quality and attribute prediction.
- Explainable context-aware recommendations.
- Persistent user preference profiles and personalized ranking.
- Reproducible dataset management and content-safe evaluation manifests.
- Incremental evaluation pipeline with embedding caching.
- Comprehensive recommendation evaluation and robustness analysis.
- Interactive Streamlit dashboard with evaluation analytics.

### Evaluation Highlights

- 872 evaluated AADB images.
- 1,744 multimodal embeddings.
- 100% aesthetic prediction coverage.
- Overall aesthetic prediction SRCC: 0.7067.
- Context-aware NDCG@5: 0.8155.
- Personalized mean NDCG@5: 0.8168.
- Personalized mean warm in-process latency: 85.62 ms.

Evaluation uses scene-level relevance proxies and synthetic preference profiles rather than human user-study judgments.

### Engineering

- Expanded automated testing and continuous integration.
- Improved optional dependency handling.
- Isolated evaluation storage and reproducible benchmarks.
- Extended API, dashboard, and evaluation documentation.
