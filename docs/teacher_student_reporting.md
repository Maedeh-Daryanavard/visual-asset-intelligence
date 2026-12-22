# Paired Teacher–Student scientific reporting and tracking

This step replays the measured benchmark described in
[Teacher–Student CPU Benchmark](teacher_student_benchmark.md).
The report uses the full per-image evidence, not copied console output and
not a fresh model inference pass.

## Verified inputs

The reporting CLI validates both raw evidence fingerprints, historical
registry descriptors, the currently checked-out benchmark source fingerprint,
the dataset manifest and source image/annotation files. It independently
recalculates the comparison and rejects any mismatch, even a changed report
with a recomputed hash. Use the same evaluation library versions as the
original comparison so exact aggregate replay is reproducible.

In PowerShell, from the project root:

```powershell
$out = "outputs/evaluation/mlops/teacher_student"
$manifest = "data/manifests/test_content_safe_872.json"
$arguments = @(
    "--manifest", $manifest,
    "--teacher", "$out/full_teacher.json",
    "--student", "$out/full_student.json",
    "--comparison", "$out/full_comparison.json"
)
python -m scripts.report_teacher_student @arguments --verify-only
python -m scripts.report_teacher_student @arguments --output-dir "$out/scientific_report"
```

The verify-only mode loads neither models nor MLflow and creates no files.
The reporting mode requires the existing evaluation extra (Matplotlib).
It publishes a new directory only after all plots and tables are complete.
Use a fresh destination for a repeat; no overwrite is supported.

## Report artifacts

- comparison.json: replayed paired aggregate evidence.
- summary.md: methodology boundary, metric table, trade-off and figure links.
- overall.csv, attributes.csv, scenes.csv: comparable aggregate tables.
- overall_quality.png: overall correlation and absolute error.
- attribute_correlations.png: per-attribute SRCC and PLCC.
- scene_performance.png: SRCC by reference scene, with counts.
- cpu_performance.png: latency and throughput in separate panels.
- deployment_footprint.png: parameters, checkpoint size and sampled peak RSS
  in their respective units.
- accuracy_efficiency.png: SRCC versus mean pipeline latency.
- prediction_scatter.png: both models versus ground truth and one another,
  retaining any values outside the unit interval.
- report_index.json: comparison fingerprint and individual artifact hashes.

No individual asset IDs, raw images, source paths or per-image rows are
exported in the report. Scatter points are individual predictions without
identifiers. The original raw evidence remains local and ignored by Git.
Reference scenes without enough observations to define correlations are
shown as N/A, not zero. Neither the figures nor the CSVs imply statistical
significance. CPU latency, throughput and sampled process RSS describe the
measured local protocol, not GPU or neuromorphic hardware or energy use.

## Local MLflow

Use the existing optional MLflow installation and evaluation dependencies,
with the same benchmark source and evaluation library versions as above.
The tracking path uses the same local SQLite store as the stored-prediction
experiment, but a dedicated experiment named
`vai-aadb-teacher-student-cpu`.

```powershell
python -m scripts.report_teacher_student @arguments `
    --output-dir "$out/scientific_report" --track
```

Tracking replays the original evidence, verifies the report index and artifact
hashes, then logs one paired run with teacher/student namespaced metrics,
trade-off metrics, both model and pipeline versions, both source evidence
fingerprints and the report index fingerprint. Undefined metrics are omitted.
Only report artifacts are uploaded to the local store. Parameters, metrics,
artifact inventory and downloaded artifact bytes are read back before marking
the run FINISHED. Errors mark the run FAILED. Repeated explicit tracking
attempts produce separate runs with the same comparison fingerprint.

The tracker uses `outputs/mlops/tracking/mlflow.db` unless an explicit
`--tracking-dir` is supplied. Inspect with the local MLflow server from
[Local MLflow experiment tracking](mlflow_tracking.md). No server is
required for logging. This operation does not promote or replace registry
entries, load checkpoints, use PostgreSQL, or modify model-serving state.

## Validation

```powershell
python -m pytest tests/test_teacher_student_benchmark.py tests/test_teacher_student_reporting.py -q
```

Tests exercise exact replay, rejection of rehashed changed metrics, honest
undefined metrics, real PNG rendering, output cleanup on failure, artifact
integrity, and the MLflow client contract. A real SQLite/MLflow test runs
only when the optional dependency is installed.
