# Scene-aware hybrid ANN-SNN deployment

Phase 5, issue #101. The inference-only implementation follows the research
notebook `VIT-teacher-SNN-3.ipynb` and its deployment export
`aesthetic_hybrid_snn_v3/deploy_hybrid_snn.pt`. This is a separate predictor;
the existing Teacher, API, database and XAI behavior are unchanged.

The verified export uses the architecture
`resnet18_2x2_plus_two_IF_head_v3`, a ResNet-18 with 2x2 adaptive pooling,
2048 visual features, 32 scene features, two IF layers of 512 and 256
units, and 12 output values. The supported deployment has 4 time steps,
2 TTA views, 10 scene indexes and 11 native attribute outputs, with
12,380,876 model parameters (verified by the loader).

Both IF states start at 0.5 on every forward. The first current is clipped
to [0,1] and both layers accumulate current, emit binary spikes at
threshold 1, and subtract emitted spikes. The mean second-layer spikes
are fed to the original linear readout. The score uses the checkpoint's
learned mean and standard deviation; attributes use the learned readout
and the original sigmoid/tanh mask. No Teacher calibration is applied.
The overall score is not clipped ("raw_score" and "overall_score" are
identical for this adapter), since the notebook's overall output was
unconstrained. Out-of-range overall values remain visible.

The evaluation transform pads/resizes and normalizes at 336x336, then
bilinearly downsamples the normalized tensor to 280x280 with antialiasing.
TTA is an average of the original and flipped tensor predictions using
independent neuron states. The path-based entry point uses the project's
existing validated RGB loader, including EXIF orientation correction;
for a file with EXIF rotation that can differ from direct notebook loading.
Both comparison paths intentionally use the same decoded image.

Checkpoint loading is offline and CPU-only, with weights-only deserialization
and strict metadata, state key, shape, dtype, finite-value, decoding mask
and parameter-count checks. Only trusted operator-provided checkpoints
should be used. The optional expected SHA256 pins bytes before loading.
The checkpoint, training-only adapter and Teacher are not copied into Git.
The existing vision/IAQA dependencies suffice: no specialized SNN framework,
pretrained weight download or MLflow install is needed for inference.

## Validation

Run the following in the project's main vision-enabled environment.
The first test file also runs without vision dependencies; the second
skips when the required optional vision dependencies are unavailable.

```powershell
python -m pytest tests/test_hybrid_student_config.py tests/test_hybrid_student_inference.py -q
```

The smoke test checks distinct reference-labeled scenes from a verified
manifest, using the existing scene-index mapping. It compares all 12
outputs against an independent transcription of the notebook's forward
control flow using the same loaded model modules and shared baseline
preprocessing, and reruns the first input after the other inputs.
It does not compare against historical notebook output files or
certify model accuracy, hardware energy, or scene-label training provenance.
The reference-labeled test deliberately bypasses the scene classifier;
a full teacher/student comparison using identical scene policies follows
in the benchmark phase.

Example (repository root; pin the verified checkpoint):

```powershell
python -m scripts.check_hybrid_student `
    --expected-sha256 f9025ae8920430d5c8125463649307465b45f74a019e1aa46af7b23d14944bbe `
    --manifest data/manifests/test_content_safe_872.json `
    --scene-limit 5 --threads 4 `
    --output outputs/evaluation/mlops/hybrid_student_smoke.json
```

The smoke report is a local ignored artifact, not a latency benchmark.

## First real CPU validation

The actual trusted deployment checkpoint was verified on the local Windows
CPU host using four PyTorch threads and the content-safe 872-image AADB
manifest. Five distinct reference scenes (animal, architecture, cityscape,
human and indoor) were selected, with T=4 and two TTA views.

| Check | Result |
|---|---:|
| Checkpoint size | 47.31 MiB |
| Deployment parameters | 12,380,876 |
| Images completed | 5 / 5 |
| Maximum absolute reference difference | 0.0 |
| Maximum absolute repeat difference | 0.0 |

The validation compared all twelve outputs with an independent transcription
of notebook control flow, not archived notebook predictions. It confirmed
repeatability after intervening inputs. The five successful timings are
smoke-test observations, not a standardized efficiency or accuracy benchmark.

## Registry integration

The existing immutable registry supports both teacher and student records.
The student adapter is `scene-aware-hybrid-snn-v3`, with the same native
attribute contract and a separately fingerprinted aesthetic checkpoint.
Its pipeline descriptor declares the supported student architecture,
input sizes, time steps, TTA, parameter count, source inventory and shared
scene checkpoint. The record is a declared composition with the scene
classifier, not evidence that a specific service configuration was run.
It does not include serving selection policy or certify checkpoint origin.

The previously validated checkpoint is pinned explicitly for registration:

```powershell
$sha = "f9025ae8920430d5c8125463649307465b45f74a019e1aa46af7b23d14944bbe"
$r = python -m scripts.manage_model_registry register-student --expected-sha256 $sha |
    ConvertFrom-Json
$v = $r.record.pipeline_version
python -m scripts.manage_model_registry verify-student `
    --expected-sha256 $sha --pipeline-version $v
python -m scripts.manage_model_registry list
```

Registration hashes local files without loading weights or altering Teacher
records. The model version identifies weights; the pipeline version also
changes if declared source files or the shared scene checkpoint change.
Keep prior records and pin their exact identifiers; do not overwrite
previous evidence. This step does not change model default selection,
enable an API endpoint, or log historical Teacher metrics against Student.
