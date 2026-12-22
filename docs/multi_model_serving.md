# Configurable scene-aware IAQA serving

Issue #102 extends the existing aesthetic prediction API with a selectable
Teacher (DINOv2 ViT) and the validated hybrid ANN-SNN Student. It does not
change trained weights, attribute scaling, Teacher calibration or Student
decoding, and does not change recommendation, assistant or visual XAI
model-selection policies.

## Configuration

Set these variables before starting the API. Restart the process when changing
configuration or replacing checkpoint files.

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `VAI_IAQA_ENABLED` | `0` | Master inference gate |
| `VAI_IAQA_DEFAULT_MODEL` | `teacher` | Default prediction and history model; `teacher` or `student` |
| `VAI_IAQA_CHECKPOINT` | Existing Teacher path | Operator-selected Teacher checkpoint |
| `VAI_IAQA_STUDENT_ENABLED` | `0` | Explicit opt-in for Student inference |
| `VAI_IAQA_STUDENT_CHECKPOINT` | `weights/iaqa/student/deploy_hybrid_snn.pt` | Trusted Student checkpoint |
| `VAI_IAQA_STUDENT_SHA256` | Not configured | Required lowercase SHA256 digest for enabled Student loading |
| `VAI_SCENE_CHECKPOINT` | Existing ResNet-18 path | Shared scene classification model |
| `VAI_IAQA_DEVICE` | `cpu` | Teacher and its scene-classifier device; Student always uses CPU |
| `VAI_IAQA_THREADS` | `4` | Positive PyTorch thread count |

No API request can supply a checkpoint path, change the scene, mutate
configuration, or load an arbitrary model. Unknown model choices receive HTTP 422.
Missing, disabled, corrupt or unpinned models are not silently replaced by the
other model. Configuration discovery reports setup, not loaded weight validity.

## API

| Method and route | Contract |
| --- | --- |
| GET `/aesthetics/models` | Both declared models, configured/default/resident metadata; no model load |
| GET `/aesthetics/model-info?model=student` | Selected model's metadata; old fields retained |
| POST `/aesthetics/predict?model=teacher` | Multipart image upload, not persisted |
| POST `/aesthetics/predict/{asset_id}?model=student` | Registered asset, exact-model/version cache and persistence |
| GET `/aesthetics/results/{asset_id}?model=student&model_version=sha256-...` | Stored result for chosen model and optional exact checkpoint version |
| GET `/aesthetics/stats` | Aggregate counts across models (unchanged) |

Omitting `model` uses the configured default, which remains Teacher. Omitting
`model_version` on historical reads means the latest stored version **within
that model name**. For reproducible evidence, provide both. Historical reads
do not enable inference or deserialize weights. A missing matching result
returns 404, never another model's result. The upload contract continues to
return a null asset ID; the existing image and upload bounds still apply.

## Runtime lifecycle

A process caches one IAQA service at a time (the selected aesthetic predictor
and its scene classifier). The model is constructed lazily. Consecutive
requests for the same configuration reuse it. Selecting the other model
drops the resident service and collects Python references before loading the
replacement; a failed replacement leaves no resident service, rather than
falling back. Classroom and development deployments should use one worker
to avoid independent model copies. This is a process-local resident-service
limit, not a guarantee of absolute RSS or accelerator memory usage.

One nonblocking inference lock spans model loading, registered-asset cache
lookup, inference and persistence. Concurrent prediction or explanation
requests receive HTTP 429; the lock is released on exceptions. Visual LIME
uses this same lock but always requests Teacher, including when Student is
the serving default, to preserve its validated scope. Student-only live XAI
and model-policy selection in recommendation/assistant/dashboard are not
enabled by this change.

## Identity and persistence

Aesthetic records continue to use `(asset_id, model_name, model_version)`,
where `model_version` identifies checkpoint bytes. Registered-asset prediction
reuse is scoped to the loaded predictor's identity; forced prediction adds a
new row under the same identity. The API checks the identity returned by
inference and the attribute contract before persistence. No schema migration
is needed. Recommendation and catalog query policies continue using their
explicit model/version scopes; the aggregate stats endpoint is deliberately
not a per-model report.

Registry records are immutable evidence. Because this change refactors shared
inference source files, current declared pipeline fingerprints can differ from
Step 82 even though checkpoint model versions are unchanged. Register and
verify the current pipelines separately; do not overwrite or delete historical
records. The existing database identity does not include the scene-checkpoint
or source-code pipeline fingerprint. Keep configuration fixed for cached
results; force a new prediction when changing the pipeline. Registry evidence
is not an attestation of the exact pipeline that produced a legacy database row.

## Validation

Model-free tests exercise lazy selection, configuration gates, repeat reuse,
single resident service, exception recovery, Student pin validation and Teacher
visual-XAI locking. The API tests use a disposable SQLite catalog, synthetic
inference and real repository persistence, including explicit version reads.
They do not require a real database or weights.

With a single local CPU API worker, the live check uses an existing verified
manifest image and uploads it in Teacher-default, Student, Student-repeat and
Teacher-return order. It verifies both pinned checkpoint identities, all twelve
outputs, scene agreement, repeatability, model discovery and unchanged database
counts. Uploads are read-only with respect to the catalog. It also checks
explicit historical reads without assuming a Student row already exists.
This is a functional integration smoke, not an accuracy or efficiency benchmark.

```powershell
python -m scripts.check_multi_model_serving `
    --manifest data/manifests/test_content_safe_872.json `
    --teacher-version $teacherModelVersion `
    --student-version $studentModelVersion `
    --output outputs/evaluation/mlops/multi_model_serving.json
```
## Initial Live CPU Validation

The multi-model serving implementation was validated using the real Teacher and hybrid ANN-SNN Student checkpoints on a Windows CPU environment with four PyTorch threads and a single API worker.

| Metric | Teacher | Student |
|---|---:|---:|
| First inference latency | 429.99 ms | 127.08 ms |
| Repeated inference latency | 450.79 ms | 109.46 ms |
| Mean observed latency | 440.39 ms | 118.27 ms |
| Maximum repeat prediction difference | 0.0 | 0.0 |
| Predicted scene | plant | plant |

The observed Student inference speedup was approximately 3.72 times, corresponding to a 73.14% latency reduction in this functional smoke test.

The validation also confirmed correct model identities, lazy loading, single-resident-model management, model switching, historical result isolation, and unchanged catalog counts.

These measurements represent initial functional validation on one image rather than a comprehensive accuracy or computational efficiency benchmark. A controlled teacher-student evaluation is addressed in Issue #103.