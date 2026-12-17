# Generated visual metadata persistence

## Model selection (exploratory)

Both pinned SmolVLM models completed the same ten CADB-matched validation
images with the same v2 prompts and controlled selection. SmolVLM-500M
matched 6/10 scene references versus 1/10 for 256M; eight versus zero
object responses passed format validation. The mean warm caption latency
was 5290.3 ms versus 2334.7 ms. Three 500M captions reached the 64-token
budget, versus zero for 256M. The sampled 500M process peak RSS was
3166.6 MiB. The user observed better caption quality in the 500M review.
These are small, exploratory observations, not estimates of object or
caption accuracy. The specialized scene classifier and IAQA predictions
remain independent. Use 500M for the next local metadata pilot; retain
256M as a supported alternative. No provider is enabled by default.

## Relational persistence

`visual_metadata_predictions` references the content-derived asset ID.
The unique identity consists of asset, provider, pinned model revision,
model name, prompt version and schema version. Different pinned models
can coexist. Each row includes:

- Caption and token-budget status (`below_limit`, `limit_reached`, or
  `unknown`). A budget flag does not establish semantic completeness.
- Machine-generated structured predictions and raw response evidence,
  including token usage and latency, in PostgreSQL JSONB.
- Execution and manifest provenance in separate JSONB context.
- Initially `unreviewed` review status and an insertion timestamp.

The pilot does not provide a review workflow. It never writes ground-truth
scene labels, aesthetic annotations, embeddings or preference profiles.
The generated objects and scene are experimental evidence, not verified
facts. The recommendation engine and dashboard are not changed here.

## Import safety

The command imports only complete, current-protocol, pinned local VLM
reports for the verified test manifest. The exact scene-balanced selected
asset order, count, filename, content-backed manifest and model/prompt
provenance must agree. Reference labels are used only to reproduce pilot
selection; they are not saved as generated metadata. Every asset must
already exist in the database. The importer refuses writes outside
`visual_asset_intelligence_evaluation`. Use `--validate-only` for an
offline read-only report check. The repository itself supports an explicit
caller-controlled transaction and is reusable for later application paths.

An identical re-import inserts zero rows and never resets review status,
creation time or original provenance. Differences in response timing alone
are ignored, but changed evidence under the same identity raises an error
and rolls back the batch. No automatic overwrite or deletion is performed.
New generation protocols should get new explicit version identifiers.

## Local verification

Run Ruff, the offline tests, and the PostgreSQL tests in the dedicated
`visual_asset_intelligence_test` database after applying migration
`5be621ca20ad`. Verify the database name before migrations. The integration
suite uses transactions rolled back after each test. Generate a separate
500M metadata report from the content-safe test manifest, with one
CADB-matched sample per scene, and import twice into the evaluation
database. The expected first result on an empty metadata table is ten
inserted; the repeat is ten unchanged. Since earlier test images were
inspected, the new test pilot is an engineering check and not a blind
quality evaluation. Do not migrate or import into the main database during
this validation step. The production-facing migration will be applied when
that environment is explicitly prepared for the next release.

In `.github/workflows/ci.yml`, append `tests/test_visual_metadata_database.py`
to the existing explicit PostgreSQL integration test command, keeping the
previous final `tests/test_preference_database.py` entry with a trailing
backslash. The base quality job discovers the offline persistence test
without extra dependencies. Do not replace unrelated workflow changes.
