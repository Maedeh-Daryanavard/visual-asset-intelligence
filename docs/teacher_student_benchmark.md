# Teacher–Student CPU Benchmark

## Scope and reproducibility

This protocol compares the registered scene-aware ViT Teacher and hybrid ANN–SNN
Student using the same verified AADB **test** manifest, image order, scene classifier
checkpoint and CPU environment. The full evaluation manifest used locally is the
content-safe set of 872 images, not the original unfiltered thesis test set.
A seeded pilot is a subset of this manifest and is not an independent test set.
Do not compare pilot metrics directly to full-manifest or thesis results.

Each model is evaluated by a separate Python process with four intra-op threads,
one inter-op thread and four OpenCV threads. The first five selected images are
used for warm-up and then measured once with all selected images. Both models
use their own trained deployment resolution, native preprocessing and configured
test-time augmentation. Both use the same predicted scene, not an oracle scene.
The Student's learned score is used as-is; the Teacher retains its checkpoint
calibration. There is no post-hoc calibration, clipping or target fitting.

## Evidence contract

- Manifest, annotation and image fingerprints are checked before and after each
  run. Registered checkpoint and source identity are also rechecked.
- Raw evidence stores asset IDs, classifier evidence, the overall and 11 native
  attribute predictions, timing components and configuration for every image.
- Separate model-run artifacts include runtime and version provenance, the
  registered pipeline descriptor, benchmark code hash and canonical evidence hash.
- Pairing verifies identical selected asset IDs/order, manifest, runtime, thread
  configuration, benchmark code, shared classifier checkpoint and predictions.
- No database or vector-index access, no recording of new catalog predictions,
  no model training and no new registration are performed.
- Artifacts are written only after successful completion. Existing output files
  are not replaced without an explicit `--overwrite`. Fingerprints detect
  accidental changes; they are not signatures or proof of authenticity.

## Metrics

Quality: overall SRCC, PLCC, MAE, RMSE and signed bias; the same regression
metrics per native attribute; mean across defined attribute SRCC values; and
reference-scene group summaries. Undefined correlation (one sample or constant
scores) is reported as null. Overall predictions outside [0, 1] are counted
rather than corrected. Unlabeled references remain in aesthetic metrics but are
excluded from shared scene-classification metrics, and their count is reported.

Efficiency: count all deployed aesthetic model parameters separately from the
shared scene classifier, aesthetic checkpoint file bytes, model loading wall
time (including checkpoint loading/verification), mean, median, P95 and P99
per-image latency, throughput and sampled process RSS. Aesthetic latency measures
the full predictor call, including native preprocessing, test-time augmentation
and score postprocessing. Pipeline latency sums validated image decoding, scene
classification and aesthetic prediction; it excludes HTTP and storage operations.
Pipeline throughput uses the measured pass wall time, including loop overhead.
Aesthetic throughput uses the sum of aesthetic call durations, not whole-process
wall time. A 50 ms sampler estimates peak process resident memory, including
Python, runtime, loaded models and temporaries; it is not GPU memory or an exact
allocator high-water mark. Both total sampled peak (after imports, including
load and warm-up) and measured-phase sampled peak are recorded.

The paired report includes Student-minus-Teacher metric deltas, parameter and
checkpoint reductions, latency speedups and sampled RSS reduction. The benchmark
checks operational and evidence integrity; no arbitrary quality threshold is
used. Performance measurements are specific to this CPU and software environment.
Neither GPU, neuromorphic hardware, FLOPs, spike operations nor energy is measured.

## Running

Run from the repository root with the existing IAQA and evaluation dependencies,
trusted local checkpoints, and verified registry descriptors for both models.
Use a fresh shell, close competing model servers and keep Hugging Face offline
after the necessary weights are cached.

For a pilot, set the shared manifest and pinned checkpoint digests:

```powershell
$manifest = "data/manifests/test_content_safe_872.json"
$t = "2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
$s = "f9025ae8920430d5c8125463649307465b45f74a019e1aa46af7b23d14944bbe"
$out = "outputs/evaluation/mlops/teacher_student"
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"

python -m scripts.benchmark_aesthetic_model --model teacher --manifest $manifest --expected-sha256 $t --seed 42 --limit 24 --warmup 5 --threads 4 --plan-only
python -m scripts.benchmark_aesthetic_model --model student --manifest $manifest --expected-sha256 $s --seed 42 --limit 24 --warmup 5 --threads 4 --plan-only
```

Check both plans pass. For measured runs omit `--plan-only` and supply
`--output "$out/pilot_teacher.json"` or `--output "$out/pilot_student.json"`.
Then replay the comparison:

```powershell
python -m scripts.compare_aesthetic_models --manifest $manifest --teacher "$out/pilot_teacher.json" --student "$out/pilot_student.json" --output "$out/pilot_comparison.json"
```

Check the pilot before running the full benchmark. For the full run, omit
`--limit` for both models and use fresh full-run output filenames. Keep all
individual reports alongside their comparison. If registry verification fails,
inspect the exact checkpoint and current pipeline source descriptor; do not
silently substitute another model version. The plan verifies identity without
model loading or artifact writes. The comparison replays metrics without model
inference. Local model checkpoints and raw evaluation artifacts are not committed.
