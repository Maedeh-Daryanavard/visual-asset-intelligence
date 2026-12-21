# Phase 5 — Model lifecycle and efficient AI architecture

Phase 5 extends the released v0.4.0 platform without changing the existing
ranking or aesthetic prediction semantics. Development is CPU-first and local;
MLflow and the compact hybrid ANN–SNN runtime are separate, optional later
integrations. No training, conversion, checkpoint download, or external tracking
server is required for the initial registry.

## Responsibilities and scope

| Component | Responsibility | Step |
| --- | --- | --- |
| Local model registry | Immutable, content-addressed declared pipeline records | 80 |
| Experiment tracking | Run configuration, dataset identity, metrics, artifact references | 81 |
| Student adapter | Actual hybrid checkpoint and audited research preprocessing | 82 |
| Serving | Explicit model selection, isolated lazy inference, compatible output contract | 83 |
| Comparative evaluation | Paired prediction and CPU resource measurements | 84 |
| Monitoring | Request timings, failures, resource and prediction distribution signals | 85 |
| Dashboard | Inspect model versions, comparisons and observed telemetry | 86 |
| Release | Integrated validation and documented limitations | 87 |

The existing scene-aware ViT is the teacher. An actual trained student
checkpoint and its implementation must be inspected before registering it as
a supported adapter; no student performance is inferred from this registry.

## Two identities, different purposes

The existing aesthetic predictor returns `model_name=scene-aware-vit` and
`model_version=sha256-<aesthetic checkpoint digest>`. The PostgreSQL prediction
history, recommendation engine and XAI APIs continue to use this identity.

The registry adds `pipeline_version=pipeline-sha256-<descriptor digest>`,
deliberately separate from the legacy identifier. Its schema-versioned
descriptor includes:

- Aesthetic and scene classifier checkpoint byte lengths and SHA-256 digests.
- The teacher adapter identifier and declared native IAQA output contract
  (overall score, eleven named attributes and ten ordered scene categories).
- SHA-256 of an explicit, sorted list of teacher inference source files,
  including model configuration, preprocessing, predictor, scene classifier
  and orchestration. Text line endings normalize to LF for Windows/Linux
  reproducibility.

The pipeline version is the SHA-256 of the UTF-8 compact JSON descriptor with
keys sorted; the prefix distinguishes it from stored prediction versions.
Moving the same checkpoint files does not change it. Changing the scene
checkpoint or an inventoried source file changes the pipeline version but
does not change the legacy version. Changing the aesthetic checkpoint changes
both. Checkpoint-specific architecture settings, calibration and TTA are
covered by the checkpoint bytes; the registry does not deserialize or audit
their contents. The declared contract reflects the existing teacher adapter,
not a new proof of actual model compatibility.

Library versions, hardware, device, thread count, runtime settings, input data,
and execution results are not part of this source/weight identity. They must
be captured separately by experiment runs. The source inventory is a bounded
code fingerprint, not a hermetic dependency graph or a signed model package.
The registry does not prove that earlier stored predictions used precisely the
same scene checkpoint and code.

## Trust and storage

- The CLI is for a trusted local operator. It accepts explicit local checkpoint
  paths; it is not exposed as an HTTP endpoint.
- Registration streams checkpoint bytes through SHA-256 without importing PyTorch
  or calling torch.load. It does not duplicate weights, download models, run
  inference, or access PostgreSQL and Qdrant.
- Each record is stored under the ignored `outputs/mlops/model_registry/`
  directory as `<pipeline_version>.json`. No absolute filesystem locations,
  images, credentials, timestamps, or model weights are stored.
- Record publication uses a completed temporary file and an exclusive hard link
  in that directory. Use a filesystem supporting hard links (e.g. NTFS). An
  unsupported filesystem fails rather than overwriting evidence.
- A repeat registration of identical evidence returns unchanged; changed
  evidence has a new identifier and never replaces an old record. Invalid,
  missing, oversized or tampered records fail closed. The registry does not
  authenticate an adversarially rewritten collection or guard against all
  concurrent filesystem modifications; use trusted files and avoid modifying
  code or checkpoints during a scan.
- Listing and verification never load models and do not write records. The
  manifest does not mean the model is approved, deployed, or benchmarked.
  Promotion policy, live compatibility checks and model selection are later
  work; nothing here changes the active serving model.

## Register the current teacher

From the repository root in an activated virtual environment:

```powershell
python -m scripts.manage_model_registry register-teacher
```

By default, the two paths match the existing reference teacher configuration:

- `weights/iaqa/vit_small_patch14_dinov2_multicol_best.pt`
- `weights/scene/best.pt`

If the deployed checkpoints are stored elsewhere, pass their actual paths
with `--checkpoint` and `--scene-checkpoint`. Relative arguments resolve against
`--root` (current directory by default); they do not consult application database
settings. Never pass an untrusted checkpoint to the model loader.

Run registration twice: expect created on the first successful registration,
unchanged when the same files are registered again. Inspect records:

```powershell
python -m scripts.manage_model_registry list
```

Read and verify a particular pinned pipeline identifier:

```powershell
$r = python -m scripts.manage_model_registry register-teacher | ConvertFrom-Json
$v = $r.record.pipeline_version
python -m scripts.manage_model_registry show --pipeline-version $v
python -m scripts.manage_model_registry verify-teacher --pipeline-version $v
```

All commands produce JSON. A verification failure exits nonzero; do not
register changed files merely to make a previously pinned check pass.
The `--registry-dir` option, when placed before the subcommand, allows a
separate test registry. The normal directory is ignored by Git.

## Tracking and evaluation design

The next step introduces optional MLflow tracking. Each experiment should
reference the registry pipeline identity, dataset manifest hash, exact
software/runtime configuration, command/configuration and result artifact
hashes. The registry is the local source/weight identity; MLflow will track
runs and their evidence without copying private research weights by default.

Teacher/student benchmarks must use the same verified asset identities,
paired reference labels, explicit native attribute scales, consistent scene
conditioning and comparable CPU thread counts, warm-up and measurement
protocols. Record predictor-only and full-pipeline latency separately, because
the scene classifier contributes overhead. Report SRCC, PLCC, mean attribute
SRCC, model parameter counts, checkpoint size, latency, throughput and sampled
memory with measured scope and missing values. Report spike metrics only if
the actual student implementation exposes them; do not assert energy savings
without suitable measurement.

Serving should keep teacher behavior as the default until explicit versioned
selection is implemented and validated. Never silently substitute models or
reuse an explanation for a different predictor. Monitoring observes operational
and distribution signals; without reference labels it is not a measurement
of accuracy or a demonstration of data drift causing predictive failures.

## Tests

```powershell
python -m pytest tests/test_model_registry.py -q
```

Synthetic files exercise identity, relocation, changed code/checkpoints,
idempotency, verification, malformed/tampered records, and CLI usage.
They do not require the dataset, model weights, a database, MLflow, or an
inference runtime. The real local checkpoint registration is a separate
engineering check.
## Initial Registry Validation

The existing scene-aware ViT teacher was successfully registered
using the original aesthetic and scene classification checkpoints.

- Aesthetic checkpoint: 173.80 MiB.
- Scene classifier checkpoint: 42.72 MiB.
- Fingerprinted inference source files: 13.
- Initial registration: created.
- Repeated registration: unchanged.
- Pinned pipeline verification: passed.
- Compatibility with the previously stored aesthetic model version: verified.
- Automated validation: 15 tests and 4 subtests passed.

The registry stores metadata and fingerprints without copying model
weights or running inference. Existing prediction records and deployed
model behavior remain unchanged.