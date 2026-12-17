# Recommendation evaluation results

Generated from the verified evaluation reports. No raw image data, asset IDs or individual query results are included.

## Protocol

- 872 content-safe AADB test images; 834 CADB-matched scene references.
- 80 queries (30 visual, 20 text, 30 hybrid).
- Main method comparison: 30 shared hybrid queries, three per scene.
- Six synthetic preference profiles; candidate pool 50; RRF k=60.
- Cutoffs: 1, 5, 10 and 20.
- Scene relevance is a proxy, not human retrieval judgments.

## Prediction validation

| Metric | Value |
|---|---:|
| Overall SRCC | 0.7067 |
| Overall PLCC | 0.7176 |
| Overall MAE | 0.1042 |
| Overall RMSE | 0.1302 |
| Mean attribute SRCC | 0.4370 |
| Scene accuracy | 82.25% |
| Scene balanced accuracy | 69.65% |
| Scene macro-F1 | 0.6962 |

![Attribute-level prediction SRCC](attribute_prediction.png)

## Main quality results (paired hybrid queries, top 5)

| Method | NDCG | Precision | Recall | Mean aesthetic |
|---|---:|---:|---:|---:|
| M1 – Visual | 0.4047 | 0.4000 | 0.0511 | 0.5351 |
| M2 – CLIP text | 0.6787 | 0.6867 | 0.0767 | 0.5393 |
| M3 – Hybrid | 0.6856 | 0.6867 | 0.0907 | 0.5290 |
| M4 – + Aesthetic | 0.6822 | 0.6800 | 0.0836 | 0.5851 |
| M5 – + Context | 0.8155 | 0.8133 | 0.1053 | 0.5875 |
| M6 – + Preference | 0.8168 | 0.8156 | 0.1051 | 0.5790 |

M6 is the equal-weight average of the six synthetic profiles.

![Ranking quality](ranking_quality.png)

![NDCG sensitivity to cutoff](cutoff_sensitivity.png)

## Paired effects at top 5

Differences are method minus control; the 95% scene-cluster bootstrap intervals are exploratory (10 clusters; no multiplicity correction).

| Contrast | Profile | Metric | Delta | 95% interval | Without other queries |
|---|---|---|---:|---|---:|
| M2 vs M1 | — | ndcg | +0.2740 | [+0.1318, +0.4083] | +0.3266 |
| M3 vs M2 | — | ndcg | +0.0069 | [-0.0559, +0.0719] | -0.0026 |
| M4 vs M3 | — | mean_aesthetic | +0.0561 | [+0.0251, +0.0980] | +0.0372 |
| M4 vs M3 | — | ndcg | -0.0035 | [-0.0329, +0.0266] | +0.0001 |
| M5 vs M4 | — | ndcg | +0.1334 | [+0.0620, +0.2138] | +0.1482 |
| M5 vs M4 | — | mean_aesthetic | +0.0024 | [-0.0160, +0.0232] | +0.0004 |
| M6 vs M6-no-preference | color-high | preference_match | +0.0098 | [+0.0037, +0.0169] | +0.0094 |
| M6 vs M6-no-preference | color-low | preference_match | +0.0305 | [+0.0115, +0.0532] | +0.0206 |
| M6 vs M6-no-preference | composition-high | preference_match | +0.0047 | [+0.0009, +0.0102] | +0.0040 |
| M6 vs M6-no-preference | composition-low | preference_match | -0.0000 | [-0.0027, +0.0027] | -0.0000 |
| M6 vs M6-no-preference | content-high | preference_match | +0.0132 | [-0.0007, +0.0268] | +0.0117 |
| M6 vs M6-no-preference | content-low | preference_match | +0.0781 | [+0.0335, +0.1523] | +0.0420 |

![Preference effects](preference_effects.png)

## Warm computational benchmark

Ten queries, five repeats per method, 300 requests total. M6 latency uses only color-high; all results match the stored rankings.

| Method | Mean (ms) | P50 (ms) | P95 (ms) | Serial requests/s | Matches |
|---|---:|---:|---:|---:|---:|
| M1 | 27.37 | 26.51 | 35.26 | 36.54 | 50/50 |
| M2 | 42.89 | 42.94 | 51.82 | 23.32 | 50/50 |
| M3 | 69.64 | 68.60 | 84.62 | 14.36 | 50/50 |
| M4 | 74.78 | 76.13 | 85.97 | 13.37 | 50/50 |
| M5 | 76.43 | 76.09 | 90.67 | 13.08 | 50/50 |
| M6 | 85.62 | 82.19 | 105.80 | 11.68 | 50/50 |

![Warm latency](warm_latency.png)

## Limitations

- Scene proxy relevance and synthetic preferences are not human judgments.
- Only ten scene clusters; confidence intervals are exploratory.
- No multiplicity correction; no formal significance claim is made.
- Sensitivity omits other queries, not other candidates.
- No parameters are tuned using this test report.
- No HTTP, concurrent workload, or cold-start latency measured.
- Throughput is reciprocal mean service time, not server capacity.
- RSS samples are process-wide post-request observations, not peak memory.
- Indexed image embeddings and predictions already exist.
- M6 uses one fixed synthetic profile.
- M6 quality averages six synthetic profiles; its latency uses color-high.
- Only exact-content duplicates and available split overlaps were removed.
- The historical model-training provenance is not independently verified.

The machine-readable aggregate results and source checksums are in [summary.json](summary.json).
