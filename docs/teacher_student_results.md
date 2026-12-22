# Teacher–Student CPU Benchmark Results

Phase 5 — Issue #103. Results from the paired full-manifest evaluation
completed on 22 December 2026. See the [benchmark protocol](teacher_student_benchmark.md)
and [reporting and tracking guide](teacher_student_reporting.md) for reproduction.

## Experimental scope

Both the scene-aware ViT Teacher and the hybrid ANN–SNN Student successfully
processed the same 872 AADB content-safe test images in the same seeded order
(seed 42), with zero failed images. This is the entire selected manifest, not
an evaluation on the original unfiltered thesis test set. Each model ran in a
separate CPU process with four intra-op threads, one inter-op thread and four
OpenCV threads; five images were used for warm-up, followed by one measured
pass. Both used the same scene-classification checkpoint and predicted scenes,
with their own native preprocessing, input resolution and test-time augmentation.
The Student uses four spiking time steps and two test-time augmentation views.
Reference scene labels were available for 834 of 872 images (95.64%); the 38
unlabeled images remained in the aesthetic evaluation.

## Predictive quality

| Metric | Teacher | Student | Student − Teacher |
| --- | ---: | ---: | ---: |
| Overall SRCC | 0.7067 | 0.6515 | −0.0552 |
| Overall PLCC | 0.7176 | 0.6721 | −0.0456 |
| Overall MAE | 0.1042 | 0.1119 | +0.0077 |
| Overall RMSE | 0.1302 | 0.1403 | +0.0101 |
| Overall signed bias | −0.0018 | −0.0081 | −0.0064 |
| Mean attribute SRCC | 0.4370 | 0.4021 | −0.0350 |

The Teacher has higher overall correlations and lower absolute error on this
manifest. The Student retains approximately 92.19% of the Teacher's overall
SRCC (ratio of the two measured correlations, not a classification accuracy
percentage). The Student's measured SRCC is higher for ColorHarmony, MotionBlur
and Symmetry, but these differences are descriptive, not statistically tested.

## CPU efficiency and deployment footprint

| Metric | Teacher | Student |
| --- | ---: | ---: |
| Aesthetic model parameters | 45,535,351 | 12,380,876 |
| Mean aesthetic predictor call (ms) | 399.85 | 95.06 |
| Mean local pipeline latency (ms) | 421.75 | 116.75 |
| Pipeline P95 latency (ms) | 504.49 | 150.72 |
| Pipeline P99 latency (ms) | 585.55 | 169.67 |
| Measured pipeline throughput (images/s) | 2.37 | 8.56 |
| Measured-phase sampled peak process RSS (MiB) | 729.66 | 547.59 |
| Measured pass wall time (s) | 367.84 | 101.87 |
| Failed images | 0 | 0 |

Relative to the Teacher, the Student achieves:

- **4.21×** mean aesthetic-predictor speedup (including predictor preprocessing,
  test-time augmentation and postprocessing).
- **3.61×** mean local-pipeline speedup, or **72.32%** lower mean latency.
- **72.81%** fewer aesthetic model parameters and **72.78%** smaller aesthetic
  checkpoint file. The shared scene classifier (11,181,642 parameters) is not
  included in these aesthetic-model reductions.
- **24.95%** lower measured-phase sampled peak process RSS.

The local pipeline includes image validation/decoding, shared scene
classification and aesthetic prediction; it excludes HTTP and storage operations.
RSS covers the process (including the runtime and both loaded pipeline
components), sampled at 50 ms intervals. It is an estimate, not GPU memory or
an exact allocation peak. The single measured pass on one CPU host does not
establish production latency or performance on another device. No GPU energy,
CPU energy, spike-operation count, or neuromorphic hardware efficiency was
measured. There was no hypothesis test or confidence-interval analysis.

## Evidence and experiment tracking

The full comparison and scientific report were independently replayed and the
artifact hashes verified. One paired run was logged to the local MLflow
experiment `vai-aadb-teacher-student-cpu`; its status, representative metric
values and artifact listing were subsequently read back through the local HTTP
tracking server. The confirmed run status was `FINISHED`.

| Provenance field | Identifier |
| --- | --- |
| Manifest SHA-256 | `852ce25e37b18a0c6540843ee9777948bfb7f68d6cfe7220b38d24206e07102e` |
| Teacher model version | `sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe` |
| Student model version | `sha256-f9025ae8920430d5c8125463649307465b45f74a019e1aa46af7b23d14944bbe` |
| Teacher pipeline version | `pipeline-sha256-8fb4cb7d0998d2d981407bb54336b03b055b351c4a82caf91faf58716c13cafc` |
| Student pipeline version | `pipeline-sha256-ef6aa0d3b8ff66c52f7b0fdf79899f7ff2b4c00cb76b4780fb962252635057a9` |
| Teacher evidence SHA-256 | `b02da64a845eca21247ff8d3fa0fba1926ff01ce6d7854a8695055b36897ba0f` |
| Student evidence SHA-256 | `ac910fd75b2e888f9873d153a1b58053398d515b33cb857acd13dd66d95c5c67` |
| Benchmark code SHA-256 | `df9f7ab412d9d0cdee8cb0000f6df6349e8a21de54949efac111ec428da4fc5e` |
| Comparison SHA-256 | `db508d30426840fd57daed9c151aefb5c362bb37571c63027642eeddcfdd082d` |
| Report index SHA-256 | `74d60c7e0930fa21835377eea4078279533aa6bc31a74e952fa3df8d6fc46efd` |
| Local MLflow run ID | `1b63f700d5514be68fd8eda5a3bfbc73` |

Local evidence is stored under `outputs/evaluation/mlops/teacher_student/`;
the scientific report directory contains seven figures, three CSV tables,
comparison JSON, a Markdown summary, and an index for the 12 report artifacts.
The MLflow database and artifact store are local under `outputs/mlops/tracking/`.
These paths are intentionally excluded from Git, as are model checkpoints and
raw images. The identifiers above aid reproducibility but are not signatures.

## Model selection implications

These measurements support offering an explicit accuracy-oriented Teacher
option and a resource-oriented Student option. They do not automatically
promote either model or change the serving default. A deployment choice should
also consider the workload's quality requirements, resource constraints and
monitoring evidence. Thresholds, drift detection and the interactive lifecycle
dashboard are follow-up work in Phase 5, not properties established by this
benchmark.
