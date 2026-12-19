# Phase 4 — Explainable AI evaluation

Aggregate results from saved, replayed numerical and visual evidence.
No image data, asset identifiers, or individual recommendation results are published.

## Protocol

- 872 manifest images; 834 eligible; 38 lack reference scenes.
- 10 completed images, one from each reference scene; fixed predicted scene during perturbations.
- Selection seed 42; seeds [42, 43]; 128 masks per seed; SLIC and region-mean replacement.
- Per-image seed averages, then equal-weight image means.
- No new model execution was needed to produce this report.

## Numerical ranking validation

| Capture | Returned / candidate pool | Attribution residual | SHAP checked | SHAP residual | Order delta | CF replay | Found / unreachable / already | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| standard | 5/20 | 0.00e+00 | 5 | 0.0 | 0.0 | 5/5 | 4 / 0 / 1 | 0.026 |
| personalized | 5/20 | 0.00e+00 | 5 | 0.0 | 0.0 | 15/15 | 4 / 8 / 3 | 0.059 |

Unreachable goals are valid outcomes under the fixed one-feature policy.
Leave-one-reference-out sensitivity is in the aggregate JSON; it measures a changed empirical baseline, not random-seed instability.

## Visual fidelity and stability

| Target | Weighted R² | Weighted MAE | Original error | Spearman | Top-k Jaccard | Sign agreement |
|---|---:|---:|---:|---:|---:|---:|
| overall_score | 0.8201 | 0.0184 | 0.0209 | 0.8329 | 0.6524 | 0.8419 |
| BalancingElements | 0.7490 | 0.0115 | 0.0112 | 0.8105 | 0.6381 | 0.8582 |
| ColorHarmony | 0.8256 | 0.0205 | 0.0194 | 0.8483 | 0.6524 | 0.8475 |
| Content | 0.7215 | 0.0453 | 0.0548 | 0.8169 | 0.6857 | 0.8359 |
| DoF | 0.6430 | 0.0122 | 0.0132 | 0.8241 | 0.6381 | 0.8918 |
| Light | 0.7505 | 0.0331 | 0.0445 | 0.8501 | 0.7123 | 0.8325 |
| MotionBlur | 0.6924 | 0.0044 | 0.0050 | 0.7907 | 0.6619 | 0.8142 |
| Object | 0.6479 | 0.0441 | 0.0463 | 0.7500 | 0.6206 | 0.8210 |
| Repetition | 0.8097 | 0.0036 | 0.0041 | 0.8290 | 0.7857 | 0.8901 |
| RuleOfThirds | 0.7086 | 0.0116 | 0.0082 | 0.7683 | 0.5690 | 0.7985 |
| Symmetry | 0.8315 | 0.0014 | 0.0016 | 0.8758 | 0.7762 | 0.9089 |
| VividColor | 0.8088 | 0.0280 | 0.0354 | 0.8795 | 0.7095 | 0.8620 |

### Pilot versus full (overlapping samples)

| Target | Pilot R² | Full R² | Pilot Spearman | Full Spearman | Pilot Jaccard | Full Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| overall_score | 0.7705 | 0.8201 | 0.8554 | 0.8329 | 0.7778 | 0.6524 |
| ColorHarmony | 0.7674 | 0.8256 | 0.8603 | 0.8483 | 0.6984 | 0.6524 |
| Symmetry | 0.7939 | 0.8315 | 0.8679 | 0.8758 | 0.8889 | 0.7762 |

The three pilot images recur in the full benchmark. Differences describe expanded scene coverage, not an independent experiment.

Undefined metrics stay undefined; ranges and defined counts are in the CSV.
Weighted R² describes local held-out surrogate fidelity, not prediction accuracy against human aesthetic judgments. MAE has native target units.

![Local fidelity](fidelity.png)

![Stability across seeds](stability.png)

![Fidelity by reference scene](scene_fidelity.png)

## Perturbation curves

| Target | Deletion advantage | Insertion advantage |
|---|---:|---:|
| overall_score | 0.0876 | 0.0669 |
| ColorHarmony | 0.1103 | 0.0802 |
| Symmetry | 0.0047 | 0.0056 |

Positive differences favor the signed LIME ordering over the mean of random orders; values have native target units.

![Perturbation advantage](perturbation_advantage.png)

## Computational cost

- Successful/failed images: 10/0.
- Model calls: 2871; cached calls: 1489; cache-hit fraction: 34.15%.
- Mean model call: 398.40 ms; wall time: 1152.55 s.
- Sampled process RSS maximum: 735.66 MiB (not an instrumented exact peak).
- Runtime: cpu, 4 threads; PyTorch 2.15.0+cpu.

## Limitations

- Ten stratified images are an engineering benchmark, not a population accuracy or reliability estimate. Reference labels can be classifier-derived.
- The pilot is a subset of the full run and is not independent validation.
- Two seeds and two random orders do not establish universal stability. Changing segmentation, replacement baseline or scene can change explanations.
- Masked images may be out of distribution; neither fidelity nor perturbation advantages establish human agreement or causal pixel importance.
- Numerical ranking checks apply to returned candidates only.
- Replay verifies saved masks, kernel weights, scores, coefficients, stability, curve score arithmetic, and hashes; it does not rerun CNN/ViT inference or establish the authenticity of arbitrary modified source data.

See the aggregate JSON for runtime, source digests, config and statistics.
