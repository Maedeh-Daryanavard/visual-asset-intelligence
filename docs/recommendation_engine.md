
# Context-Aware Recommendation Engine

## 1. Overview

The recommendation engine integrates multimodal retrieval,
aesthetic intelligence, contextual compatibility, and
explainable ranking into a unified recommendation pipeline.

The system combines:

- DINOv2 visual embeddings
- CLIP semantic embeddings
- Qdrant vector retrieval
- PostgreSQL structured metadata
- Scene-aware image aesthetic quality assessment
- Weighted reciprocal rank fusion
- Context-aware recommendation
- Missing prediction policies
- Contribution-based ranking explanations

## 2. Architecture

The architecture separates offline model inference from
online recommendation.

### Offline processing

1. Image validation and ingestion.
2. DINOv2 embedding extraction.
3. CLIP embedding extraction.
4. Scene classification.
5. Overall aesthetic score prediction.
6. Prediction of 11 aesthetic attributes.
7. Vector indexing and relational metadata storage.

### Online processing

1. Validate the recommendation request.
2. Apply optional structured metadata filters.
3. Retrieve visual and semantic candidates.
4. Fuse retrieval rankings.
5. Retrieve stored aesthetic predictions in a batch.
6. Calculate normalized ranking components.
7. Resolve missing prediction data.
8. Calculate recommendation scores.
9. Rerank candidates.
10. Generate contribution-based explanations.
11. Return the top-K recommendations.

Online recommendation does not require running the
aesthetic prediction model for every candidate.

## 3. Ranking formulation

The recommendation score is defined as:

R(i) = wr * Sr(i) + wa * Sa(i) + wc * Sc(i)

Where:

- Sr: normalized retrieval score.
- Sa: normalized aesthetic score.
- Sc: scene context compatibility.
- wr: retrieval weight.
- wa: aesthetic weight.
- wc: context weight.

Initial default weights:

| Criterion | Weight |
|---|---:|
| Retrieval | 0.60 |
| Aesthetic quality | 0.25 |
| Context compatibility | 0.15 |

Inactive criteria are removed and active weights
are normalized.

These weights are configurable initial defaults,
not empirically optimized parameters.

## 4. Context compatibility

Two context matching modes are supported:

- Exact scene matching.
- Confidence-weighted scene matching.

Exact matching is the default.

Classifier confidence is used as a heuristic in the
confidence-weighted mode and should not be interpreted
as a calibrated probability.

## 5. Missing prediction policies

Three policies are supported:

| Policy | Behavior |
|---|---|
| retrieval_only | Fall back to retrieval when permitted |
| redistribute | Redistribute weights among available criteria |
| exclude | Exclude candidates missing required criteria |

Candidates are excluded when no permitted weighted
criteria remain available.

Missing prediction data is distinguished from a valid
prediction with a low score.

## 6. Explainability

Each recommendation includes:

- Original retrieval rank.
- Final recommendation rank.
- Normalized component scores.
- Effective ranking weights.
- Individual criterion contributions.
- Final recommendation score.
- Human-readable ranking explanations.
- Prediction availability and model provenance.

Explanations describe the implemented ranking function.
They do not establish causal relationships or explain
the internal decisions of the underlying neural networks.

## 7. Integration evaluation

The initial evaluation uses 20 indexed images.

| Component | Count |
|---|---:|
| PostgreSQL assets | 20 |
| DINOv2 vectors | 20 |
| CLIP vectors | 20 |
| Aesthetic predictions | 20 |
| Attribute predictions | 220 |
| Prediction coverage | 100% |

### Functional experiments

| Experiment group | Passed |
|---|---:|
| Recommendation integration | 23/23 |
| Missing prediction policies | 10/10 |
| Metadata filtering | 10/10 |

All 43 functional experiments satisfied their
implemented validation conditions.

### Context-aware ranking

Across ten target scene experiments, eight returned
a top-ranked image with the requested predicted scene.

One target scene had no eligible matching candidate
because the query image was excluded.

Among the nine target scenes with eligible matching
candidates, eight achieved a top-1 predicted scene match.

These results describe predicted scene agreement,
not independently annotated recommendation relevance.

### Aesthetic ranking

Mean predicted aesthetic scores among the top five
recommendations:

| Retrieval | Baseline | Context-aware |
|---|---:|---:|
| Text-only | 0.5798 | 0.6705 |
| Image-only | 0.5289 | 0.7024 |
| Hybrid | 0.5452 | 0.6940 |

These results demonstrate the influence of aesthetic
and contextual criteria on the implemented ranking.

They do not establish improvements in human preference
or user satisfaction.

## 8. CPU performance benchmark

### Experimental configuration

- Platform: Windows.
- Device: CPU.
- PyTorch: 2.15.0+cpu.
- Indexed images: 20.
- CPU thread configurations: 2, 4, and 8.
- Recommendation scenarios: 8.
- Warm-up requests per configuration: 5.
- Measured requests per configuration: 100.
- Total measured requests: 2,400.
- Total warm-up requests: 120.
- Execution: sequential.
- Candidate pool limit: 20.
- Final recommendation limit: 5.

### Mean latency comparison

All values are in milliseconds.

| Scenario | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|
| Text-only | 23.682 | 15.116 | 19.223 |
| Image-only | 4.050 | 3.217 | 3.239 |
| Hybrid | 24.623 | 16.935 | 19.246 |
| Hybrid filtered | 24.166 | 18.652 | 17.485 |
| Retrieval baseline | 21.538 | 18.127 | 17.932 |
| Confidence-weighted | 16.585 | 16.645 | 17.703 |
| Missing predictions | 16.372 | 18.515 | 17.643 |
| Empty filter | 0.896 | 0.680 | 0.706 |

### Hybrid recommendation performance

| Metric | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|
| Mean latency (ms) | 24.623 | 16.935 | 19.246 |
| P95 latency (ms) | 32.815 | 20.973 | 25.471 |
| P99 latency (ms) | 35.017 | 40.483 | 32.912 |
| Sequential requests/s | 40.61 | 59.05 | 51.96 |
| Sampled max RSS (MiB) | 586.97 | 589.26 | 589.05 |
| Ranking stability | 100% | 100% | 100% |

### Latency breakdown

Hybrid recommendation with four CPU threads:

| Component | Mean latency (ms) |
|---|---:|
| Multimodal retrieval | 13.7309 |
| Metadata retrieval and preparation | 2.6655 |
| Reranking and result construction | 0.4415 |
| Total external engine latency | 16.9347 |

The four-thread configuration reduced mean hybrid
latency by approximately 31.2% compared with two
threads and increased sequential throughput by
approximately 45.4%.

Four threads are selected as the initial recommended
online configuration.

This is an experimental recommendation rather than
a globally optimal or automatically enforced setting.

### First-request latency

| CPU threads | First request (ms) |
|---|---:|
| 2 | 6460.14 |
| 4 | 6144.06 |
| 8 | 6192.99 |

First-request latency includes lazy CLIP model loading
but excludes complete process and database initialization.

## 9. Identified limitations

### Missing-data ranking bias

Removing unavailable criteria can increase the final
score of a candidate.

Consequently, retrieval-only fallback and weight
redistribution may unintentionally favor candidates
with incomplete prediction data.

This behavior requires further evaluation.

### Candidate-dependent scores

Metadata filtering changes the candidate pool and
can alter reciprocal rank fusion scores.

Recommendation scores should therefore not be treated
as absolute image quality scores or directly compared
across unrelated requests.

### Evaluation limitations

- The initial dataset contains only 20 images.
- Repeated requests use controlled query inputs.
- Ranking stability is not recommendation accuracy.
- Scene agreement uses predicted scene labels.
- Aesthetic improvements use predicted scores.
- No independent human relevance judgments are used.
- Ranking weights have not been optimized.
- P99 estimates are based on 100 measured requests.
- Concurrent request handling is not benchmarked.
- HTTP and network overhead are not included.
- Sampled RSS is not true peak memory consumption.
- Scalability to large collections remains unverified.
- Model provenance does not yet identify every
  preprocessing and scene-classification dependency.

## 10. Reproducibility

Run the functional experiments:

```powershell
python scripts/evaluate_recommendation_integration.py
python scripts/evaluate_missing_prediction_policies.py
python scripts/evaluate_recommendation_filters.py
```

Run the performance benchmarks:

```powershell
python benchmarks/benchmark_recommendation.py --threads 2 --repeats 100 --warmup 5
python benchmarks/benchmark_recommendation.py --threads 4 --repeats 100 --warmup 5
python benchmarks/benchmark_recommendation.py --threads 8 --repeats 100 --warmup 5
```

The experiments require the corresponding indexed
dataset, stored predictions, model configuration,
PostgreSQL database, and Qdrant collections.

Generated experimental reports are stored in the
ignored outputs directory.

## 11. Current development status

The core recommendation engine and initial integration
experiments have been implemented.

Remaining work includes:

- Final repository regression testing.
- Recommendation command-line interface.
- Recommendation REST API.
- API integration testing.
- User preference integration.
- Recommendation quality evaluation.
- Dashboard integration.
- Deployment and release preparation.
## Command-Line Interface

The recommendation engine is accessible through a
dedicated command-line interface supporting text,
indexed images, hybrid queries, metadata filters,
ranking explanations, and JSON output.

See the [Recommendation CLI documentation](recommendation_cli.md)
for usage examples, integration evaluation, and
performance results.