# IAQA Model Monitoring

## Step 85.B — operation telemetry foundation

This optional, local monitoring layer records the outcomes of the two aesthetic
prediction API routes. It is deliberately separate from the catalog database,
MLflow experiment store, inference runtime, model registry and benchmark
implementation. It does not load models, change predictions, import training data,
or change existing model/pipeline fingerprints. No database migration or new
dependency is required.

### Scope and event contract

- `POST /aesthetics/predict`: record the prediction operation after the upload
  passes size/extension checks and is materialized in a temporary directory.
- `POST /aesthetics/predict/{asset_id}`: record the model lease, cache lookup,
  inference (when needed), and catalog persistence after the existing asset/path
  prechecks. Only a successfully committed fresh prediction is marked inferred.
- Cache hits are separate successful operations without prediction observations
  or inference latency. Cached historical scores are not new drift samples.
- Busy (429), model unavailable (503), invalid image (400 within the operation),
  content conflict (409), and unexpected operation failures have distinct
  outcomes; failures have no prediction observation. Requests rejected before
  these operation boundaries are not counted. Read-only history, model discovery,
  offline batches, and visual LIME perturbations are not monitored here.
- The requested model can be null (default selection). A successful operation
  obtains model name and exact checkpoint digest from the prediction; a registered
  operation binds the acquired identity before its cache lookup. Failures before
  an identity is known remain unattributed rather than borrowing a resident
  model's identity.
- `operation_ms` is elapsed wall time inside the above boundary, potentially
  including model loading, lock acquisition, cache access and commit. The
  telemetry write itself, upload transfer and HTTP serialization are excluded.
  `inference_ms` is copied from a fresh IAQA service response, including its
  image validation/decoding, hashing, scene classification and prediction.
  Neither timing should be assumed identical to the separate Step 84 benchmark
  protocol's component timings.
- A fresh observation includes the native overall score, all 11 attribute scores,
  predicted scene label/index and confidence (if present). Native scores are
  finite, not clipped. These are predictions, not ground-truth labels.
- The event contains no asset ID, input bytes, filename, file path, request ID,
  user identity, authorization data or exception message. The event timestamp
  is server UTC; outputs and timestamps are still potentially sensitive.

The checkpoint digest is **not** a full pipeline version. It cannot alone prove
that scene weights, preprocessing, software and runtime are identical to the
reference benchmark. Later drift evaluation must verify reference provenance
and report any unresolved comparability. Quality degradation requires labeled
evaluation; drift in output distributions is not proof of reduced accuracy.

### Local opt-in settings

From the repository root in an isolated test server shell:

```powershell
$env:VAI_MONITORING_ENABLED = "1"
$env:VAI_MONITORING_DIR = "outputs/mlops/monitoring"
$env:VAI_MONITORING_MAX_EVENTS = "10000"
```

The feature is off by default. When disabled, it does not create files or
initialize the database, and unused monitoring settings are ignored.
The operator-controlled directory is not a request argument. The fixed store
file is `events.sqlite3`; supported retention is 1–100,000 rows, default 10,000.
Keep it under the ignored `outputs/` tree and restrict access to local operators.
Do not place it in a shared or publicly served directory.

Each completed monitored operation attempts a short, atomic SQLite insert and
row-count retention update. The oldest committed rows are removed when the
limit is exceeded. This is a bounded row inventory, not a byte quota, secure
erasure policy, or indefinite history. SQLite may retain free pages or temporary
journal files. Separate short-lived connections allow ordinary readers and
multiple calling threads. A writer waits at most 100 ms for a SQLite lock
per lock attempt; this is not a guaranteed wall-clock deadline for disk I/O.
Writing is synchronous, so some overhead is possible. The serving lease is
released before recording. Use one Uvicorn worker on the current CPU host
to preserve the existing one-resident-model constraint.

If configuration, validation, storage or locking fails, the monitoring event
is dropped; the inference response or original exception is unchanged. The
process-local recorded/dropped counters support health diagnostics; they reset
on restart and cannot account for requests lost in a process crash. Warnings
are rate-limited and do not contain input data or error strings. This is
best-effort local monitoring, not a durable audit trail.

### Model-free verification

```powershell
python -m pytest tests/test_mlops_telemetry.py tests/test_multi_model_api.py -q
```

The core tests exercise actual disposable SQLite storage, bounded retention,
version/outcome filtering, privacy, malformed evidence, fail-open behavior,
and a locked database. The API tests use the existing synthetic model services
and disposable catalog to exercise upload, registered prediction, cache and
busy behavior. They do not download checkpoints or access the real catalog.

To read a recent bounded window locally, without creating an empty store:

```powershell
@'
from visual_asset_intelligence.mlops.monitoring import MonitoringSettings

settings = MonitoringSettings.from_env()
events = settings.store().recent(limit=20)
for event in events:
    print(event.observed_at, event.source, event.outcome,
          event.model_name, event.inference_ms)
'@ | python -
```

Settings in a shell are inherited by a newly launched server; changing another
shell does not reconfigure a running process. No monitoring API, resource
sampler, baseline comparison, statistical alerts, or dashboard is introduced
by this foundation yet. These are subsequent Step 85 tasks.

## Step 85.C — performance and resource monitoring

Each enabled monitoring operation can now attach an optional resource observation
using the existing vision extra's psutil dependency. Resource collection defaults
to enabled when monitoring is on, and can be disabled independently:

```powershell
$env:VAI_MONITORING_ENABLED = "1"
$env:VAI_MONITORING_RESOURCES = "1"
```

With monitoring disabled, psutil is not imported by the recording path. If
psutil or its OS counters are unavailable, if resource collection is disabled,
or if a sample fails validation, the event is still recorded without resources.
Old Step 85.B events without the new optional field continue to be readable;
there is no SQLite schema migration. Do not downgrade readers to 85.B after
writing resource-bearing events.

### Resource measurement semantics

The collector obtains two snapshots around the operation:

- Current process cumulative user + system CPU time; the nonnegative delta is
  stored in milliseconds, with the monotonic sample interval. The ratio
  `100 * process_cpu_time_ms / sample_interval_ms` is CPU utilization in units
  where 100% corresponds to one fully utilized logical CPU. Values can exceed
  100% on multithreaded workloads; they are not percentages of the entire host.
- Resident set size (RSS), in MiB, before and after the operation.
- Host available and total RAM in MiB and host used-memory percentage at the
  ending snapshot, as reported by psutil.

Sampling excludes children, requires no sleeping interval or sampling thread,
and occurs outside the timed API operation where possible. Intermediate memory
peaks are not measured. The process readings include other work in the same API
process, including concurrent requests, and resources are not uniquely attributable
to a model or request. They may include model load, cache and persistence costs.
In particular, RSS is not a GPU allocation or a measured peak like the separate
Step 84 benchmark. Host RAM includes unrelated processes. The arithmetic mean
of CPU percentages is an unweighted mean across sampled operations, not a
continuous utilization measurement, and CPU-time deltas of overlapping
operations must not be added as exclusive model CPU time.

### Aggregate monitoring report

A read-only report can summarize a bounded window without inference, catalog
access, MLflow, or an active API server:

```powershell
python -m scripts.summarize_monitoring `
    --directory outputs/mlops/monitoring `
    --window-minutes 60 `
    --limit 10000 `
    --output outputs/evaluation/mlops/monitoring/performance_summary.json
```

Omit `--output` to print the aggregate JSON instead. Existing report files
are not overwritten; use a new filename. The reader does not create an empty
telemetry database. A missing or empty store produces `no_observed_events`,
not fabricated scores. The optional `--end-utc` timestamp enables a reproducible
half-open window [start, end), measured by event completion time in UTC.

The report includes global totals, exact (model name, checkpoint version)
groups, and separately grouped failures with only a requested selection known.
The latter are not attributed to an unverified checkpoint. The report uses:

- Successful operations = inferred + cache hit.
- Failed operations = all other monitored outcomes, including busy, conflict,
  invalid image, unavailable and unexpected error.
- Failure rate = failed / observed operations; service error rate =
  (unavailable + error) / observed operations. Busy and cache-hit rates also
  use observed operations as denominator.
- Operation latency over all observed outcomes; inference latency over fresh
  successful inferences only; cache operation latency over cache hits only.
- Count, mean, minimum, P50, P95, P99 and maximum, using linearly interpolated
  empirical quantiles. Empty metric samples are null, not zero.
- Observed operations, successes and fresh inferences per second = respective
  recorded count / requested window duration in seconds.
- Resource coverage, missing sample counts and resource distributions for all
  operations and fresh inferences separately.

The CLI first reads up to the latest configured read limit of committed rows
(default 10,000, maximum 100,000), then filters by UTC window. The report exposes
rows read, rows in window and whether the read limit was reached. It cannot
establish complete traffic coverage: retention, dropped events, inactive
monitoring and prevalidation exclusions can omit requests. An observed rate
of zero only means no corresponding retained events in the window. These rates
are not a saturation benchmark or a guaranteed production throughput. Reports
contain aggregate data and checkpoint identity but no per-image predictions.
In particular, the observed operation metrics must not be directly interpreted
as the controlled Step 84 benchmark's measured pipeline latency or throughput.

### Validation

```powershell
python -m pytest tests/test_mlops_performance_monitoring.py tests/test_mlops_telemetry.py -q
```

The tests use deterministic fake CPU/memory snapshots and real disposable
SQLite stores, exercise optional dependency and sampling failure behavior,
check time-window boundaries, rates and percentile arithmetic, separate
checkpoint versions and unknown outcomes, and verify that empty stores and
missing resources remain explicit. Actual live workloads and drift detection
are validated in subsequent steps.

## Prediction distribution drift

The monitoring reference is derived from the verified full-manifest paired
Teacher/Student benchmark (Step 84), not from an unverified population or a
different checkpoint. Prepare the reference in the repository root:

```powershell
$out = "outputs/evaluation/mlops/teacher_student"
$baseline = "outputs/evaluation/mlops/monitoring/drift_baseline.json"
$arguments = @(
    "--manifest", "data/manifests/test_content_safe_872.json",
    "--teacher", "$out/full_teacher.json",
    "--student", "$out/full_student.json",
    "--comparison", "$out/full_comparison.json",
    "--output", $baseline
)
python -m scripts.prepare_monitoring_baseline @arguments
python -m scripts.prepare_monitoring_baseline @arguments --verify-only
```

Preparation validates the benchmark source digest, registry records, manifest
and sampled asset inventory, replays the full paired comparison, and refuses a
partial pilot. It performs no model inference, catalog writes or MLflow
tracking. The resulting bounded JSON is exclusive-create; verify-only
independently reconstructs and checks it. It contains sorted **marginal**
native predictions (overall score and 11 attributes), counts of the ten
predicted scene categories, and evidence, manifest, comparison, checkpoint
and reference pipeline fingerprints. Sorting columns independently removes
per-image row associations; there are no asset identifiers, image paths,
reference labels or image contents. Prediction distributions can still be
sensitive and should remain in ignored local outputs. The embedded hash
checks accidental integrity; it is not a signature or authentication.

Compare retained observed fresh predictions with this reference:

```powershell
python -m scripts.evaluate_monitoring_drift `
    --baseline $baseline `
    --directory outputs/mlops/monitoring `
    --window-minutes 60 `
    --min-samples 30
```

The optional `--output` writes a new aggregate JSON report (never overwrites).
The time window and retention/read-limit semantics match the performance
summary, including optional `--end-utc`. Only successful fresh inference
contributes a prediction; cache hits and failed operations are excluded.
Both the recorded model name and checkpoint version must exactly match a
reference. New/unmatched versions are enumerated, not silently compared to
an existing model. All reference models appear in reports even if no live
rows match. At least 30 reference and 30 observed samples per model are
required by default (configurable minimum of at least two); otherwise
statistics are null and the result is `insufficient_samples`. A completely
empty store or window does not create data or imply zero drift.

### Statistical protocol

For each native numerical output:

- Two-sided two-sample Kolmogorov–Smirnov statistic and descriptive p-value,
  using SciPy's automatic method selection.
- First Wasserstein distance in the original score's units.
- Population Stability Index (PSI), using `sum((q-p)*ln(q/p))` after adding
  1e-6 to each normalized bin probability and renormalizing each distribution.
- Jensen–Shannon **divergence** in bits (base 2, bounded from 0 to 1),
  computed from the unsmoothed probabilities with zero contributions omitted.
- Fixed ten equal-width bins over the overall score's nominal [0,1] range
  or each attribute's native range ([-1,1] or [0,1]), plus explicit underflow
  and overflow bins. Internal boundaries belong to the upper bin; endpoints
  of the nominal range belong to interior bins. Native values are never
  clipped. Bin counts and fractions are exposed for inspection.

Predicted scene frequencies use the canonical ten categories, including
zero-count categories, with PSI and Jensen–Shannon divergence only.
This is drift in **predicted** scene composition, not labeled scene accuracy.

These statistics are descriptive. A matched checkpoint does not verify
the actual live preprocessing, scene classifier, TTA or complete pipeline
identity. AADB is an offline reference, not necessarily representative of
future usage. Repeated images are not deduplicated and multiple comparisons
and correlated observations limit inference from KS p-values. The system
does not infer accuracy regression or concept drift without live labels.
The minimum sample rule is an operational screening rule, not a statistical
power guarantee. This step emits metrics and availability states, not
calibrated alarms, model promotions or retraining decisions. Alert policy
and live workload validation follow separately.

### Validation

```powershell
python -m pytest tests/test_mlops_drift.py tests/test_mlops_performance_monitoring.py tests/test_mlops_telemetry.py -q
```

Tests replay synthetic full paired benchmark evidence, reject altered
evidence and partial pilots, compare identical and disjoint distributions,
check tails and categorical counts, enforce model/window/budget separation,
and inspect a disposable read-only telemetry window after inserting test
events. The production baseline must be built and verified using the real
local artifacts; synthetic tests are not evidence of production drift.

## Read-only monitoring API and configurable screening policy

Monitoring remains opt-in via `VAI_MONITORING_ENABLED=1`. The API is intended
for the trusted local development environment (bind to 127.0.0.1). This
configuration switch is **not authentication**. Do not expose monitoring
endpoints publicly without a separate authentication/access-control layer.

| Endpoint | Purpose |
| --- | --- |
| GET /monitoring/config | Configuration states, limits and process-local counters |
| GET /monitoring/performance | Retained-operation and resource summaries |
| GET /monitoring/drift | Verified-reference comparison or explicit unavailable state |
| GET /monitoring/alerts | Evaluate operator-defined screening thresholds |
| GET /monitoring/snapshot | Consistent performance, drift and alert sections |

All report routes accept only `window_minutes` (1–1440, default 60) and
`limit` (1–10000, default 1000). The server rejects unknown options, including
paths, thresholds and reference choices. A single bounded snapshot reads
committed telemetry once, with one common UTC time window for all sections.
No raw event payloads or marginal reference samples are returned. The
read-only API does not create missing stores, write predictions, load model
weights or contact MLflow. The process-local nonblocking report lock limits
concurrent report generation; a busy report returns 429. Disabled or broken
monitoring returns 503 for report requests. Successful responses use
`Cache-Control: no-store`. Missing or invalid baseline and optional evaluation
dependencies are reported separately without hiding performance evidence.
The counters are process-local (since API process start), not lifetime
traffic totals.

The baseline path is server-controlled by `VAI_MONITORING_BASELINE` (default
`outputs/evaluation/mlops/monitoring/drift_baseline.json`). The API validates
the bounded reference envelope and fingerprint; the operator should run
baseline preparation with --verify-only to independently replay the original
benchmark evidence before use. The baseline configuration status means a local
file and required packages are present, not that the file has already been
validated by a report.

Alerts are disabled unless an operator explicitly sets
`VAI_MONITORING_POLICY` to a trusted local policy JSON file. The supplied
[example policy](../configs/monitoring_alert_policy.example.json) is a
**demonstration**, not a calibrated production policy. It configures:

- Global observed service error rate (unavailable + error / operations).
- Per-checkpoint fresh inference P95 latency.
- Global sampled host RAM usage P95, not per-model peak memory.
- Per-checkpoint and output PSI / Jensen–Shannon divergence, including
  predicted scene composition.

Thresholds can be disabled individually using JSON null. Each configured
threshold uses a strictly-greater-than comparison; equality is within the
threshold. Minimum sample counts are separate for each signal. No reference,
unknown checkpoint, missing resources or insufficient observations are
explicitly not evaluated. Configuration and report responses expose the
canonical policy fingerprint. Invalid policy files do not disable independent
performance/drift summaries. The checks can report triggered,
within_threshold or not_evaluated; the overall alert state prioritizes any
trigger, otherwise distinguishes entirely unevaluated, partial evaluation
and within-threshold results. Within-threshold results are not a declaration
of production health: traffic coverage is unknown and the thresholds have
not been calibrated against an independent live population. No external
notifications, model switching or automatic retraining occur.

### Empty-store HTTP validation

Use a fresh, nonexistent directory and explicitly configured reference and
policy. The server must use the same local paths as the validation client.
For example, set these variables before starting the API:

```powershell
$env:VAI_MONITORING_ENABLED = "1"
$env:VAI_MONITORING_DIR = "outputs/mlops/monitoring_step85e_empty"
$env:VAI_MONITORING_BASELINE = "outputs/evaluation/mlops/monitoring/drift_baseline.json"
$env:VAI_MONITORING_POLICY = "configs/monitoring_alert_policy.example.json"
```

With the API running on 127.0.0.1, from another terminal:

```powershell
python -m scripts.check_monitoring_api `
    --directory outputs/mlops/monitoring_step85e_empty `
    --baseline outputs/evaluation/mlops/monitoring/drift_baseline.json `
    --policy configs/monitoring_alert_policy.example.json
```

The check validates configuration, fingerprint provenance, bounded and
read-only GET operations, both checkpoint references, synchronized reports,
missing-data alert semantics and unchanged reference/policy files. It rejects
a preexisting test directory rather than deleting or writing telemetry.
It is an empty-store contract test, not a live inference quality or load
benchmark. Real workload validation follows separately.

## Controlled live inference workload

The workload validation uses the real local CPU Teacher and Student
checkpoints and a verified subset of the full reference manifest. With
the default 36 unique images (seed 42), both models receive the same image
sequence, for 72 fresh upload predictions. Teacher runs first, then Student,
to avoid repeated checkpoint swaps and respect the one-resident-model
limit. It requires a freshly started single-worker API, an isolated
nonexistent telemetry directory, enabled resource collection, and the same
verified baseline and alert policy as the client. Never run other prediction
requests concurrently with this validation.

Set the existing CPU serving configuration (see
[multi-model serving](multi_model_serving.md)), enable monitoring, and use
a new directory such as `outputs/mlops/monitoring_step85f_workload`. Example
client command from the repository root:

```powershell
python -m scripts.check_monitoring_workload `
    --manifest data/manifests/test_content_safe_872.json `
    --baseline outputs/evaluation/mlops/monitoring/drift_baseline.json `
    --policy configs/monitoring_alert_policy.example.json `
    --directory outputs/mlops/monitoring_step85f_workload `
    --samples-per-model 36 `
    --selection-seed 42 `
    --base-url http://127.0.0.1:8000 `
    --output outputs/evaluation/mlops/monitoring/live_workload.json
```

The client verifies the complete manifest and matches the reference digest
and checkpoint identities. The workload is bounded to at most 100 unique
images per model and must satisfy the configured sample requirements. It
does not send registered-asset prediction requests, alter models, train,
download weights, log to MLflow, or write catalog predictions. It separately
checks existing aesthetic catalog counts before and after the workload.

Two prevalidation requests (invalid model and unsupported file extension)
must be rejected without a telemetry row. An intentionally malformed
JPEG-suffixed file exercises the observed invalid-image outcome, with no
prediction or inference latency and no acquired checkpoint identity
reported by this upload boundary. Expected retained events at the default
size are 73 (72 inferred and one invalid image), no cache hits or service
errors, and zero dropped events since fresh process start. Cache-hit and
other failure paths are covered by the dedicated automated contract tests;
the live workload intentionally avoids potentially writing registered
predictions.

The audit checks each HTTP prediction's native outputs and inference
duration against the corresponding committed row, requires resource samples
for both models at the policy minimum, and reads one shared monitoring
snapshot. It regenerates performance, drift and alert summaries from the
local retained rows using the same production aggregation functions and
the returned window boundaries, and requires exact report parity. It
validates that the snapshot read does not modify telemetry, baseline or
policy bytes. The success JSON is exclusive-create, contains aggregate
snapshot results and selection/reference fingerprints rather than individual
asset IDs or paths, and stays under ignored outputs.

This is a controlled end-to-end **integration validation**, not an
independent statistical quality assessment or a production load benchmark.
Images are sampled from the same reference population, so finite-sample
distribution differences and illustrative policy violations are expected
possibilities. Triggered alerts are not by themselves a validation failure.
Process resource metrics are not per-model peak memory, and cold loading
affects operation latency. The workload does not establish true traffic
coverage or full live pipeline equivalence. If validation fails, keep the
existing evidence, investigate the failure, and use a new directory and
report path with a fresh API process when intentionally rerunning.

## Reproducible workload report

After stopping the isolated API, replay the successful workload offline.
The reporting command checks the manifest, selection, baseline, policy
and retained SQLite evidence against the saved snapshot. It uses no
model inference, API server or MLflow. The original HTTP response/event
parity and unchanged catalog observations come from the workload
validator; they cannot be independently reobserved by the offline report.

```powershell
$reportArgs = @(
    "--manifest", "data/manifests/test_content_safe_872.json",
    "--baseline", "outputs/evaluation/mlops/monitoring/drift_baseline.json",
    "--policy", "configs/monitoring_alert_policy.example.json",
    "--directory", "outputs/mlops/monitoring_step85f_workload",
    "--workload", "outputs/evaluation/mlops/monitoring/live_workload.json"
)
python -m scripts.report_monitoring_workload @reportArgs --verify-only
python -m scripts.report_monitoring_workload @reportArgs `
    --output-dir docs/evaluation/mlops/monitoring
```

The second command requires the evaluation plotting dependencies and a
new destination directory. It publishes only aggregate performance,
resource, distribution and alert evidence in the
[controlled workload report](evaluation/mlops/monitoring/report.md)
and two plots. Keep raw workload JSON, SQLite events, baseline
distributions, checkpoints and local datasets under ignored paths.
Do not interpret alerts against the benchmark reference as demonstrated
production drift or as evidence of a degradation in prediction accuracy.
The workload is small, paired, sequential and controlled; the separate
[teacher–student benchmark](teacher_student_results.md) provides the
full-manifest quality and comparative efficiency results.
