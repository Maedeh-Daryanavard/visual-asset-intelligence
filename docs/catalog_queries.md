# Controlled natural-language catalog queries

Issue #73: a finite structured query language over the application catalog.
Stage A implements the compiler, repository and standalone CLI. Stage B binds
catalog_query as the seventh assistant tool, using the existing single-use
confirmation lifecycle and FastAPI routes.

## Architecture and scope

English question -> exact supported grammar -> strict CatalogQuery ->
trusted SQLAlchemy SELECT recipe -> PostgreSQL read-only transaction ->
validated bounded result with provenance.

The question is never SQL. Neither the user nor a language model may supply
raw SQL, arbitrary table or column names, operators, functions, joins,
connection strings, model versions, or executable code as query arguments.
The trusted application operator supplies the exact specialist model version.
SQLAlchemy constructs parameterized statements; the CLI displays the SQL
template with placeholders, not interpolated values. This is a restricted
semantic query interface, not unrestricted text-to-SQL.

| Operation | Example | Semantics |
| --- | --- | --- |
| asset_count | How many images are in the catalog? | All ingested assets |
| scene_count | How many landscape images? | Latest matching predicted scenes |
| scene_distribution | Count images by scene | Nonempty predicted-scene groups |
| aesthetic_summary | What is the average aesthetic score? | Count, mean, minimum, maximum |
| top_aesthetic | Show the top 5 landscape images by aesthetic score | Stored IAQA score, then asset ID for ties |
| visual_metadata_coverage | How many images have visual metadata? | Distinct assets with non-rejected generated metadata |

The summary and top operations support one optional known scene label;
ranking limits are bounded to 1–10 (default 5 for structured requests).
Unknown or ambiguous natural-language requests return clarification.
The supported examples are deliberately narrow and English-only. Recognized direct questions do not load an LLM; optional
typed routing does not expand the query language.

### Prediction and coverage semantics

Scene and aesthetic queries select the latest prediction per asset matching
the operator's trusted scene-aware-vit model version, using predicted_at and
record ID as the tie-break. They exclude assets without that version, not
just those without any prediction. Unknown stored scene labels group as
unrecognized, rather than being silently counted as other. Empty summaries
return count zero and null statistics; empty ranks give an empty list.

VLM coverage counts distinct assets across all stored VLM versions and
reports approved, unreviewed and the union of both. The two status counts
may overlap. Rejected observations do not count as eligible metadata.
This is coverage, not factual accuracy; no caption content is returned.

### Guardrails and limitations

- Strict schema, forbidden extra fields, enumerated operations and scenes.
- Compiler uses only trusted SELECT recipes; no arbitrary raw SQL.
- Existing PostgreSQL read-only transaction factory; statement timeout 15s.
- Bounded result sizes and finite numeric output; no file paths, profile
  records, raw captions, credentials or arbitrary database introspection.
- CLI previews by default; execution requires an explicit flag and expected
  database name, checked in the same read-only session.
- The evaluation smoke checks exact evaluation database identity, manifest
  asset IDs, trusted model provenance, query results and unchanged counts
  and selected inventories. It does not prove bitwise storage integrity.
- This is not a general SQL sanitizer, database permission sandbox, or
  multi-user service. Existing application DB credentials may have write
  permission. Public deployment would require a dedicated least-privilege
  read-only role, authentication, authorization and broader load testing.
- Counts and scores represent stored catalog records and model predictions,
  not verified ground truth or live model inference.

No new package, database migration, model download, or Qdrant collection
is required. Unit tests cover the pure-language contracts, parameterized
PostgreSQL compilation and query semantics on in-memory SQLite (a minimal
metadata projection is used because SQLite does not implement JSONB).
The real evaluation smoke validates the actual PostgreSQL schema separately.

## Assistant integration

The same /assistant/plan, /assistant/execute and /assistant/cancel routes
now support the seventh tool, catalog_query. The preview contains only the
operation and applicable scene/limit arguments. SQL compilation and
database execution occur only after a valid confirmation token is consumed.
Client-supplied SQL, replacement plans, or tool arguments are not accepted
by the execute endpoint. The server binds the database query service with
the same operator-configured IAQA version as the other image tools.

Direct supported catalog questions take precedence over generic image
search, caption and individual aesthetic requests. Catalog-shaped questions
that are unsupported do not fall through to unrelated image tools. A selected
asset or conflicting scene/result count must be cleared or made consistent.
The existing six image tools retain their own schemas and behavior.

### Optional Qwen operation proposal

In qwen_fallback mode an explicit catalog: prefix can select a second,
limited paraphrase grammar. For example:

- Catalog: give me the total number of registered photos
- Catalog: tell me the number of landscape photographs
- Catalog: give me a breakdown of images by scene
- Catalog: report the mean aesthetic score for plant images
- Catalog: list the 3 highest scoring landscape images by aesthetics
- Catalog: tell me how many images have generated visual observations

Qwen outputs one typed operation label only. The independently matched
paraphrase supplies the expected operation and all scene/limit values.
A mismatch, invalid output, unsupported question, or model resource failure
results in clarification rather than execution. The prefix does not unlock
arbitrary natural language or SQL. This deliberately conservative
agreement check trades coverage for predictable behavior. Ordinary direct
questions work without Qwen even when fallback mode is configured.
The same ephemeral provider and 4.5 GiB RAM guard are reused. The model
is closed after each live proposal. No model is loaded to execute a plan.

### Recorded stage A validation

The isolated 872-image evaluation catalog passed all eight PostgreSQL
queries against independent Python calculations, as well as read-only and
inventory checks. The user-reported focused test run passed 42 tests.
Measured stored IAQA results included:

| Measurement | Result |
| --- | ---: |
| Ingested assets | 872 |
| Latest matching predicted landscape images | 93 |
| Overall mean aesthetic score | 0.523373 |
| Landscape mean aesthetic score | 0.545068 |
| Highest stored overall aesthetic score | 0.935612 |
| Distinct assets with non-rejected VLM metadata | 15 |
| Distinct assets with approved VLM metadata | 0 |

These are stored model predictions and pilot enrichment coverage, not
ground-truth labels or human judgments. Counts are specific to the
evaluation catalog and configured model version.

### Reproduction of stage B

Run the focused agent/catalog tests, the model-free catalog routing
evaluation and the real catalog assistant API smoke. The standalone
routing evaluator optionally loads the pinned local Qwen model and
reports operation and guarded-plan matches separately on six authored
paraphrases. It performs no database query or tool execution. Low RAM,
model failures and incorrect proposals must not be reported as successful
inference. The HTTP smoke compares all eight confirmed query results with
the stage A report and a fresh independent reference; it checks
cancellation, rejection of changed requests, one-time execution, existing
image-tool previews and unchanged selected inventories. It can run in
rules mode without loading Qwen or vision models.

## Recorded stage B validation

Local Windows run, Python 3.12.2, CPU-only Qwen/Qwen2.5-0.5B-Instruct at
the existing pinned revision, four threads and 6.25 GiB available RAM at
the start of the real routing evaluation:

| Check | Result |
| --- | --- |
| Focused catalog/agent/API tests | 140 passed; 95 subtests passed |
| Synthetic expected-label operation proposals | 6/6 exact |
| Synthetic guarded plans | 6/6 exact |
| Real Qwen operation proposals | 4/6 returned accepted typed operations; 3/6 exact |
| Real Qwen guarded plans | 3/6 ready and exact; 3/6 clarification |
| Unsupported routing cases blocked before model (offline smoke) | 4/4 |
| Tool executions during either routing benchmark | 0 |
| Confirmed catalog queries via real local HTTP | 8/8 |
| Database inventory comparison after HTTP smoke | Unchanged |

The real Qwen run correctly routed asset counts, scene distribution and
visual metadata coverage. Scene count and top aesthetic ranking returned
no accepted proposal; aesthetic summary selected visual metadata coverage
instead. All three unresolved or wrong proposals clarified. The 50% exact
rate applies only to these six authored paraphrases, not all questions.
The offline labels are constructed from expected answers and do not measure
LLM quality. HTTP query validation used rules mode, not real HTTP Qwen
fallback; successful HTTP inference remains a separate evaluation task.

The HTTP smoke verified the isolated evaluation database, model version,
seven available tools, rejection of raw SQL and malformed/conflicting
requests, cancellation, confirmation and replay protection, unchanged
selected inventories and existing image-tool previews. The 422 and 409
responses in negative cases were expected. The one Starlette test-client
deprecation warning does not indicate a failed test.

## Commands

From the repository root, with the existing database dependencies:

```powershell
python -m pytest tests/test_catalog_question_planning.py tests/test_catalog_queries.py tests/test_catalog_agent_integration.py -q
python -m scripts.evaluate_catalog_routing --offline --output outputs/evaluation/llm/catalog_routing_offline.json
python -m scripts.evaluate_catalog_routing --threads 4 --output outputs/evaluation/llm/catalog_routing_qwen.json
```

The latter uses the cached model and requires at least 4.5 GiB available
RAM. The PostgreSQL integration tests use only the dedicated test database
with VAI_RUN_DB_TESTS=1 and an up-to-date Alembic schema. They include
a no-row UPDATE rejection check inside a verified read-only transaction.

The following real-data commands require VAI_DB_NAME set to
visual_asset_intelligence_evaluation and the existing evaluation artifacts.
Run the HTTP command with a local assistant server configured in rules mode
with the same database, vector storage and specialist version (see
[assistant runtime settings](assistant_api.md)):

```powershell
python -m scripts.check_catalog_queries --manifest data/manifests/test_content_safe_872.json --live-tools-report outputs/evaluation/llm/live_agent_tools.json --output outputs/evaluation/llm/catalog_query_validation.json
python -m scripts.check_catalog_assistant_api --manifest data/manifests/test_content_safe_872.json --catalog-report outputs/evaluation/llm/catalog_query_validation.json --routing-mode rules --output outputs/evaluation/llm/catalog_assistant_api.json
```

Keep full model and per-query reports in the ignored outputs directory.
These fixed checks do not constitute an adversarial security audit or
human evaluation of unrestricted text-to-SQL.
