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