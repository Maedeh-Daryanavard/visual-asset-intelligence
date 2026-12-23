# Live Model Monitoring — Controlled CPU Workload

Phase 5 — Issue #104. Offline replay of successful Step 85.F validation.
The original retained SQLite rows, baseline and policy were rechecked
against the saved shared snapshot; no model inference was performed.

## Protocol and outcomes

- 36 distinct reference images per model; seed 42.
- Same image selection; Teacher then Student; single resident model.
- 872 reference predictions per checkpoint.
- 73 retained operations; 72 fresh predictions; 1 intentional observed invalid image.
- 2 prevalidation rejections excluded.
- 0 cache hits; 0 dropped events.
- Observed service error rate: 0.00%.
- Original workload reported unchanged catalog counts and response/event parity.
- Offline replay confirmed performance, drift and alert snapshot parity.

## Inference latency and resource observations

| Metric | Teacher | Hybrid ANN–SNN Student |
| --- | ---: | ---: |
| Mean inference (ms) | 382.84 | 107.11 |
| P50 inference (ms) | 376.69 | 108.63 |
| P95 inference (ms) | 443.43 | 120.07 |
| P99 inference (ms) | 477.35 | 126.46 |
| Fresh resource samples | 36 | 36 |
| Mean process CPU (%) | 377.36 | 383.28 |
| Mean post-operation RSS (MiB) | 751.33 | 618.50 |
| P95 host RAM used (%) | 63.62 | 62.80 |

Mean inference speedup: **3.57×**, latency reduction: **72.02%**.

![Observed CPU inference latency](latency.png)

Process-level RSS and CPU are not exclusive model allocations or peak memory.
These timings are API-observed inference durations, not HTTP end-to-end
latency or a saturation benchmark. Model loading can contribute to
operation latency but is not timed separately; sequential order may
influence resource readings.

## Prediction distribution drift

| Output | Model | KS | PSI | JSD (bits) | Wasserstein (native units) |
| --- | --- | ---: | ---: | ---: | ---: |
| overall_score | teacher | 0.1544 | 0.9967 | 0.0710 | 0.0349 |
| BalancingElements | teacher | 0.1756 | 0.0593 | 0.0098 | 0.0199 |
| ColorHarmony | teacher | 0.0915 | 0.0912 | 0.0133 | 0.0237 |
| Content | teacher | 0.1483 | 0.1651 | 0.0292 | 0.0690 |
| DoF | teacher | 0.1505 | 0.7560 | 0.0427 | 0.0547 |
| Light | teacher | 0.1269 | 0.6050 | 0.0488 | 0.0423 |
| MotionBlur | teacher | 0.1581 | 0.0011 | 0.0002 | 0.0069 |
| Object | teacher | 0.1394 | 0.0714 | 0.0127 | 0.0765 |
| Repetition | teacher | 0.1567 | 0.1124 | 0.0109 | 0.0108 |
| RuleOfThirds | teacher | 0.1983 | 0.1566 | 0.0278 | 0.0269 |
| Symmetry | teacher | 0.1309 | 0.0919 | 0.0052 | 0.0027 |
| VividColor | teacher | 0.1064 | 0.6705 | 0.0363 | 0.0412 |
| Predicted scenes | teacher | N/A | 0.9212 | 0.0686 | N/A |
| overall_score | student | 0.1153 | 1.0162 | 0.0596 | 0.0259 |
| BalancingElements | student | 0.1403 | 0.1617 | 0.0108 | 0.0150 |
| ColorHarmony | student | 0.1212 | 0.1345 | 0.0137 | 0.0239 |
| Content | student | 0.0896 | 0.1000 | 0.0168 | 0.0423 |
| DoF | student | 0.1095 | 0.0739 | 0.0131 | 0.0410 |
| Light | student | 0.0909 | 0.9363 | 0.0588 | 0.0208 |
| MotionBlur | student | 0.0959 | 0.0074 | 0.0013 | 0.0035 |
| Object | student | 0.1467 | 0.4109 | 0.0476 | 0.0647 |
| Repetition | student | 0.1188 | 0.0264 | 0.0038 | 0.0048 |
| RuleOfThirds | student | 0.1577 | 0.1067 | 0.0145 | 0.0145 |
| Symmetry | student | 0.1412 | 0.0280 | 0.0017 | 0.0023 |
| VividColor | student | 0.1278 | 0.2480 | 0.0361 | 0.0347 |
| Predicted scenes | student | N/A | 0.9212 | 0.0686 | N/A |

![Observed prediction distribution comparison](drift.png)

## Alert policy screening

Overall status: **triggered**.

| Triggered | Within threshold | Not evaluated |
| ---: | ---: | ---: |
| 9 | 47 | 0 |

| Model | Feature | Metric | Observed value | Threshold |
| --- | --- | --- | ---: | ---: |
| scene-aware-vit | overall_score | population_stability_index | 0.9967 | 0.2500 |
| scene-aware-vit | DoF | population_stability_index | 0.7560 | 0.2500 |
| scene-aware-vit | Light | population_stability_index | 0.6050 | 0.2500 |
| scene-aware-vit | VividColor | population_stability_index | 0.6705 | 0.2500 |
| scene-aware-vit | predicted_scenes | population_stability_index | 0.9212 | 0.2500 |
| scene-aware-hybrid-snn | overall_score | population_stability_index | 1.0162 | 0.2500 |
| scene-aware-hybrid-snn | Light | population_stability_index | 0.9363 | 0.2500 |
| scene-aware-hybrid-snn | Object | population_stability_index | 0.4109 | 0.2500 |
| scene-aware-hybrid-snn | predicted_scenes | population_stability_index | 0.9212 | 0.2500 |

The thresholds are demonstration settings, not calibrated production SLOs.
Alert triggers are not integration-test failures and do not initiate retraining.
The selected images come from the reference population itself; finite-sample
differences can trigger distribution metrics. These results establish neither
production drift nor model accuracy degradation. No independent live labels,
complete traffic coverage or full pipeline equivalence have been established.

## Evidence provenance

| Identifier | SHA256 / version |
| --- | --- |
| Manifest | `852ce25e37b18a0c6540843ee9777948bfb7f68d6cfe7220b38d24206e07102e` |
| Comparison | `db508d30426840fd57daed9c151aefb5c362bb37571c63027642eeddcfdd082d` |
| Baseline | `fd9de7d187108a2bea42bb474012fd9228d0dcd94a2bb9d62df9af27f834c8cc` |
| Policy | `943a42194384989a6553299eec0207f8e2d5609831bbee015301dbf6c21a0f72` |
| Image selection | `8f812cef411d82a65f1c6505b423a4b775d3f9b87a1da047f50f34e3232f6195` |
| Workload JSON bytes | `d7d685e3c5db2dd83bf7508edd4d65232ea401799d849cd192cace25d1a5802f` |
| Telemetry SQLite bytes | `526dc2eafcea65d2a899bb0561f83ceed34b83371647c6061c31a0021a795f63` |
| teacher checkpoint | `sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe` |
| student checkpoint | `sha256-f9025ae8920430d5c8125463649307465b45f74a019e1aa46af7b23d14944bbe` |

The digests support reproducibility and accidental-integrity checks,
not authenticity. Original raw observations and workload artifacts remain
in ignored local outputs. The published report contains only aggregates.
