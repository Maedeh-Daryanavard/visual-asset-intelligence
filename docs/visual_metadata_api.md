# Generated visual metadata read API

The incremental CPU engineering run added five 500M predictions to the ten
pilot observations, for 15 of 872 evaluation assets. It took 48.46 seconds
for the five new assets, inclusive of model initialization and persistence.
A fully covered pilot scope did not load the model. The subsequent plan
reported 15 covered and 857 remaining. These are engineering measurements,
not caption/scene/object accuracy estimates.

The local HTTP validation passed all five checks against the isolated
evaluation database: pagination (15 predictions), asset-specific evidence,
raw evidence and bounded provenance, existing assets without matching
metadata, and missing/invalid inputs with read-only route enforcement.
Swagger exposed all three GET routes. The offline API, persistence and
incremental suite passed 30 tests and 18 subtests. No inference or write
occurred during API validation. The main database was not targeted;
upgrade its schema explicitly before using these endpoints there.

## Routes

| Method | Route | Meaning |
| --- | --- | --- |
| GET | `/visual-metadata` | Paginated versioned predictions |
| GET | `/visual-metadata/assets/{asset_id}` | Predictions for an existing asset |
| GET | `/visual-metadata/records/{prediction_id}` | Full stored prediction evidence |

List endpoints accept `limit` (1–100, default 20), `offset` (nonnegative),
`model_name` (exact match), and `review_status` (`unreviewed`, `approved`,
`rejected`). Rows are ordered by asset ID and prediction ID; totals count
prediction records, not distinct assets. All versions remain accessible.
No automatic "best" or "latest" policy is implied. A known asset without
matching predictions returns an empty page (200); an unknown asset or
record is 404. Invalid inputs return 422. Missing optional database
dependencies, unavailable database, or inconsistent stored evidence return
503 without exposing backend error details.

Summaries identify generated evidence explicitly, keep generated scene and
object fields separate from authoritative annotations, and expose parse,
token-budget and review statuses. Detail responses add raw model evidence
and a whitelisted execution context. Local image paths, credentials and
arbitrary execution settings are not part of the public projection.
Stored evidence is validated against its relational identity before it is
returned. Model text is untrusted data: a downstream LLM must not interpret
captions or raw output as instructions or as automatically verified facts.
No review workflow or authentication is added here; this is a local API.

All endpoints are GET-only. They never perform VLM inference, download model
weights, create predictions, change review status or update asset/IAQA
records. The reader accesses the database selected by the existing
application configuration; the local smoke test uses only the isolated
Evaluation DB. The API remains discoverable without `[database]` dependencies
and returns 503 in that configuration. No new migration is needed.

## Local smoke test

Start the API using the evaluation database and existing evaluation vector
storage. Bind to loopback (127.0.0.1). Run
`scripts.validate_visual_metadata_api` against the verified test manifest
with `--expected-count 15`, assuming the preceding 15-image pilot. It checks
pagination, metadata identity, provenance, coverage distinction and invalid
inputs without writing data. Stop the local server and restore environment
variables when finished. Do not point the server at a primary catalog for
this validation.

The existing PostgreSQL integration test file now covers the read repository
as well as write idempotency and coverage. Include that file in the CI
PostgreSQL integration test job; base quality CI discovers offline API tests
without database or ML dependencies.
