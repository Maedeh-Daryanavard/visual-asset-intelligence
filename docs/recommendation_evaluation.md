# Recommendation performance evaluation

The system is evaluated in a separate, manifest-driven environment. This document
describes the experimental protocol and how to reproduce the reports.

**Results:** [aggregate results and charts](evaluation/results.md) ·
[machine-readable summary](evaluation/summary.json).

## Dataset and reference design

The available AADB files contained 9,958 images and 9,958 annotation rows. A
filename audit found 127 validation/test overlaps. Removing those test entries
and one additional exact-content cross-split duplicate yielded the 872-image
content-safe test subset, of which 834 images have CADB-matched scene labels.
The remaining 38 have unknown reference scene labels.

The audited manifest is used for model prediction validation. Scene-proxy
retrieval judgments exclude unknown reference scenes and, for image-containing
queries, the query asset itself before retrieval. The scene classes are balanced
at the query level, not the image level. No predicted scene label is substituted
for a missing reference label.

The recommendation benchmark contains 80 queries: 30 visual, 20 textual, and
30 hybrid. All six main approaches are compared on the same 30 hybrid queries
(three per scene). Native visual and text queries are reported separately.
The 872 image embeddings and predictions are precomputed in the isolated
evaluation database and vector store; the primary development database is not
used.

## Compared methods

| Method | Retrieval | Aesthetic | Context | Preference |
|---|---|---:|---:|---:|
| M1 | DINOv2 visual | 0 | 0 | 0 |
| M2 | CLIP text | 0 | 0 | 0 |
| M3 | Hybrid RRF | 0 | 0 | 0 |
| M4 | Hybrid RRF | 0.25 | 0 | 0 |
| M5 | Hybrid RRF | 0.25 | 0.15 | 0 |
| M6 | Hybrid RRF | 0.20 | 0.15 | 0.20 |

The retrieval weights in M4, M5 and M6 are 0.75, 0.60 and 0.45,
respectively. Hybrid fusion uses equal visual and semantic weights and RRF k=60.
Every retrieval modality uses a candidate budget of 50. M3 through M6 use
the same top-50 fused pool per query; all quality metrics are evaluated at
K=1, 5, 10 and 20. Context matching is exact with the known query target
scene. Candidate context is predicted by the model.

The M6 ablations remove preference, aesthetic, or context individually and
renormalize the remaining weights while preserving their ratios. Six synthetic
profiles target high or low color, composition and content attributes.
Preference satisfaction is measured against AADB reference annotations rather
than the model predictions used for ranking.

## Metrics, robustness and efficiency

- Prediction: SRCC, PLCC, MAE, RMSE, bias, eleven attribute correlations, and
  scene accuracy, balanced accuracy and F1 scores.
- Recommendation: NDCG, precision, recall, hit rate, reciprocal rank, mean
  reference aesthetics, scene match, preference match and intra-list diversity.
- Robustness: paired per-query contrasts, 2,000 scene-cluster bootstrap
  resamples (seed 42), sensitivity across cutoffs, and a separate analysis
  excluding queries with the heterogeneous `other` scene.
- Efficiency: ten fixed hybrid queries (one per scene), five repeats per
  method, warm serial in-process requests, 50 candidates and top five
  returned assets. M6 uses the `color-high` profile. The benchmark includes
  retrieval, metadata access and reranking as applicable, and verifies
  that returned IDs match the quality evaluation.

## Reproduction

From the repository root, install the evaluation extra along with the
existing runtime extras and development tools:

```powershell
python -m pip install -e ".[dev,vision,iaqa,database,retrieval,evaluation]"
```

Follow [dataset management](dataset_management.md) and the
[incremental evaluation pipeline](incremental_evaluation_pipeline.md) to
prepare the local AADB data, the verified manifest, the isolated
`visual_asset_intelligence_evaluation` database, and the vector collections.
The example uses `data/manifests/test_content_safe_872.json` and
`outputs/evaluation/vector_store`. Dataset files, credentials, weights and
raw outputs are not committed.

Generate the benchmark and reference artifacts:

```powershell
python -m scripts.prepare_query_benchmark --manifest data/manifests/test_content_safe_872.json --output data/evaluation/queries/scene_benchmark.json --seed 42

python -m scripts.prepare_evaluation_references --manifest data/manifests/test_content_safe_872.json --benchmark data/evaluation/queries/scene_benchmark.json --output-dir data/evaluation/relevance
```

Run the isolated, read-only evaluation. Stop the local application first
if it holds the Qdrant storage lock.

```powershell
$env:VAI_DB_NAME = "visual_asset_intelligence_evaluation"
try {
    python -m scripts.evaluate_predictions --manifest data/manifests/test_content_safe_872.json --output outputs/evaluation/metrics/prediction_metrics.json
    if ($LASTEXITCODE -ne 0) { throw "Prediction evaluation failed" }

    python -m scripts.evaluate_comparative --manifest data/manifests/test_content_safe_872.json --benchmark data/evaluation/queries/scene_benchmark.json --relevance data/evaluation/relevance/scene_relevance.json --profiles data/evaluation/relevance/preference_profiles.json --storage outputs/evaluation/vector_store --dinov2-dir outputs/evaluation/test_872/dinov2 --output outputs/evaluation/metrics/comparative_evaluation.json --threads 4
    if ($LASTEXITCODE -ne 0) { throw "Comparative evaluation failed" }

    python -m scripts.benchmark_evaluation --manifest data/manifests/test_content_safe_872.json --benchmark data/evaluation/queries/scene_benchmark.json --relevance data/evaluation/relevance/scene_relevance.json --profiles data/evaluation/relevance/preference_profiles.json --storage outputs/evaluation/vector_store --comparison outputs/evaluation/metrics/comparative_evaluation.json --output outputs/evaluation/metrics/computational_performance.json --threads 4 --repeats 5 --seed 42
    if ($LASTEXITCODE -ne 0) { throw "Performance benchmark failed" }
}
finally {
    Remove-Item Env:VAI_DB_NAME -ErrorAction SilentlyContinue
}
```

Analyze the saved reports without contacting the database or loading models:

```powershell
python -m scripts.analyze_comparative_robustness --input outputs/evaluation/metrics/comparative_evaluation.json --output outputs/evaluation/metrics/robustness_analysis.json --seed 42 --resamples 2000

python -m scripts.generate_evaluation_report --metrics-dir outputs/evaluation/metrics --output-dir docs/evaluation
```

Only the generated aggregate documentation and plots belong in
`docs/evaluation/`. The full per-query rankings, private source filenames,
model artifacts and raw datasets remain local.

## Interpretation and limitations

The experiment is a controlled engineering evaluation, not a human preference
study. Scene-proxy labels evaluate category-level relevance, not fine-grained
semantic intent. Synthetic preferences do not represent measured user
satisfaction. Composition preferences show weaker differentiation than color
and content. Small scene classes, 10 bootstrap clusters, repeated query
prompts and multiple exploratory contrasts limit statistical generalization.
Independent verification of historical model training is not available; the audit
only establishes the available split and exact-content exclusions.

The timing results are machine- and workload-dependent. They exclude cold
model startup, image ingestion, image embedding extraction, image aesthetic
inference and HTTP/concurrent server workloads. Serial throughput is
the reciprocal of mean service time, not measured concurrent capacity.
Process RSS measurements are post-request observations, not peak memory.
