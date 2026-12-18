# Live, bounded agent tools

The original six image tool names bind to existing application search and
catalog services. The seventh tool, catalog_query, binds a finite typed query
compiler and read-only PostgreSQL service. No model is given SQL, a shell,
image file paths, credentials, a writable repository or a dynamically imported
function. A valid plan still requires explicit caller confirmation.

## Reused application functionality

| Tool | Implementation | Evidence |
| --- | --- | --- |
| image_search | CLIP SemanticSearchEngine | Ranked image IDs, basename, similarity |
| visual_similarity | DINOv2 VisualSearchEngine | Matches from existing vectors; excludes self |
| asset_details | PostgreSQL public projection | Catalog metadata; no file path |
| aesthetic_results | AestheticRepository.get_latest | Stored specialist prediction and attributes |
| visual_metadata | PostgresVisualMetadataReader | Approved first, then labeled unreviewed; never rejected |
| recommend_images | RecommendationEngine / HybridSearchEngine | Text-driven ranking and numeric contributions |
| catalog_query | CatalogQueryService | Bounded counts, summaries, ranks and metadata coverage |

The recommendation adapter selects a fixed candidate pool of 30 with at most ten
returned results, uses the trusted IAQA version, and does not apply personalized
preferences or arbitrary metadata filters. Target scene is optional; the existing
ranking weights and retrieval-only missing-prediction policy are retained.
The version is supplied by the application, not by the model. The isolated smoke
derives it from the one existing specialist version in the evaluation database.

The read adapters and recommendation aesthetic lookups use PostgreSQL read-only
transactions with a fixed statement timeout. The manager is provided by the caller
and its lock is shared; no new model or vector store is constructed per request.
No image prediction, metadata generation, indexing, asset mutation, or profile
changes occur. CLIP text encoding uses the existing lazy runtime. The live smoke
sets Hugging Face offline mode before loading that runtime and does not load Qwen,
IAQA or SmolVLM. It uses existing evaluation data and does not start a web server.

Evidence is explicitly projected. Missing assets return not_found, missing
predictions return no_evidence, and invalid service outputs fail instead of being
silently repaired. Retrieval scores are similarity values, not factual confidence
or probability. Aesthetic scores and generated observations are model predictions.
Unreviewed VLM text is untrusted data, not an instruction; even approved metadata
is not automatically verified ground truth. Captions are capped at 512 characters
for agent evidence with an explicit projection truncation flag. The registry still
enforces its total JSON byte-size limit. Raw response payloads are not included.

## Validation

Unit tests exercise the boundaries using mocked existing services (no DB or models).
The live script verifies the 872-image manifest, actual database name, read-only
transaction, exact asset-ID inventories in both existing Qdrant collections, and
availability of stored VLM metadata. It executes six fixed operator-authorized calls,
four missing-ID checks and an explicit confirmation-gated catalog lookup. It
compares database row counts, asset/version inventories and vector asset IDs before
and after. These checks are not a full database or filesystem bitwise integrity
audit. Qdrant local opening may change its own housekeeping metadata, but the
tool handlers have no indexing or collection mutation operation.

This is a single-catalog, local-development implementation. Authorization and
per-tenant filtering must be added before multi-user use. The tool adapters do not
provide full resource isolation, an OS sandbox, arbitrary natural language SQL
or a public execution endpoint. Future RAG and assistant-response composition must
treat every returned text field as data. The live smoke is functional validation,
not a new retrieval quality benchmark. The separate [catalog query validation](catalog_queries.md)
checks the seventh tool against independent reference calculations and
confirmation-based HTTP execution.
