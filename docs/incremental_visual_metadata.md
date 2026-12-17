# Incremental visual metadata extraction

The 500M test persistence pilot processed ten images, accepted ten object
formats, matched three scene references, and reached about 3152 MiB of
sampled peak RSS. Importing it into the evaluation database inserted ten
rows; re-importing the same report inserted zero and retained ten. Format
validation and persistence do not establish factual accuracy. Keep VLM
scene and object outputs separate from the dedicated IAQA and scene models.

## Extraction policy

Use `scripts.extract_visual_metadata_incremental` with exactly one scope:

- `--per-scene 1 --seed 42`: reproduce the engineering pilot selection.
- `--limit N`: first N images in verified manifest order.
- `--all`: entire verified test manifest.

The scope is selected before checking PostgreSQL. All selected assets must
already exist in the isolated evaluation catalog. Existing evidence is
matched by asset ID, provider, model name, pinned revision, prompt version
and schema version; review status does not change coverage. A rejected row
is not silently regenerated. Select a different explicitly supported model
or introduce a separately versioned protocol for new evidence.

`--max-new` caps the number of missing images processed in a run (default
10). Remaining missing assets are deferred. `--plan-only` queries coverage
and writes a summary without loading the model or writing to the database.
An entirely covered scope also performs no model loading. Generation uses
CPU, cached pinned checkpoints only, and the same v2 protocol as the pilot.
No reference annotations are passed to the model. In particular, ordinary
`--limit` and `--all` scopes do not require reference scene labels.

Each generated prediction is committed in its own transaction before the
next image. An error stops the run, preserving previously committed rows.
Running the same command recalculates coverage from PostgreSQL, rather than
trusting a possibly incomplete JSON report. Rechecking image bytes before
inference detects a change after manifest verification. Existing repository
idempotency/conflict checks remain in force if another process inserts an
identity concurrently. This is safe conflict detection, not a distributed
work queue; use one extractor process on the local CPU.

The report records selected, cached, scheduled, deferred, inserted, failed,
not attempted and remaining counts, plus the identity of each scheduled
asset and outcomes. `inference_attempted` indicates whether generation was
attempted; it does not certify successful model initialization. A passed
run may still have deferred images. Plan-only and fully cached runs do not
import optional ML dependencies through the inference path. A failure
before planning may produce no report. A crashed process may not finish
writing its report; committed database contents are authoritative.

## Local verification

Use the existing test-only migration from the persistence step; no schema
migration is required here. Run the offline incremental and persistence
unit tests, followed by the six integration tests in
`test_visual_metadata_database.py` on the dedicated test database.

Set `VAI_DB_NAME=visual_asset_intelligence_evaluation` for CLI smoke tests.
First repeat the ten-image pilot scope. Expect cached=10, scheduled=0,
inserted=0 and inference_attempted=false. Plan across the 872-image test
manifest with `--all --max-new 5 --plan-only`; on the initial pilot catalog,
expect 10 cached, 5 scheduled and 857 deferred. Then run the same scope
without `--plan-only`. Expect five newly inserted rows if all succeed.
A subsequent plan should show fifteen cached. Do not execute a full
872-image inference job during this CPU smoke test. These are engineering
checks, not a blind quality evaluation. The CLI rejects the main database.
