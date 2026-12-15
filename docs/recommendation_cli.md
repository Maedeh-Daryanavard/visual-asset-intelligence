
# Recommendation CLI

## 1. Overview

The recommendation CLI provides command-line access to the
context-aware visual asset recommendation engine.

It combines multimodal retrieval, predicted aesthetic quality,
scene compatibility, structured metadata filtering, and
transparent ranking explanations.

The CLI supports:

- Text-based recommendation
- Indexed image-based recommendation
- Hybrid image-text recommendation
- Configurable ranking weights
- Scene-aware reranking
- Metadata filtering
- Missing prediction policies
- Model version selection
- Human-readable explanations
- Structured JSON output

## 2. Architecture

```mermaid
flowchart TD
    A[CLI Arguments] --> B[Argument Validation]
    B --> C[Recommendation Request]
    C --> D[Recommendation Engine]
    D --> E[Hybrid Retrieval]
    E --> F[Qdrant Vector Search]
    E --> G[PostgreSQL Metadata]
    D --> H[Batch Aesthetic Metadata Retrieval]
    H --> I[Context-Aware Reranking]
    I --> J[Ranking Explanations]
    J --> K[Console Output]
    J --> L[JSON Output]
```

The CLI reuses the existing recommendation engine rather
than implementing independent ranking logic.

Aesthetic predictions are retrieved from PostgreSQL.
No online aesthetic inference is required during ranking.

## 3. Requirements

- Python virtual environment with project dependencies
- PostgreSQL database with current migrations
- Indexed DINOv2 and CLIP embeddings
- Stored aesthetic predictions for the requested model version
- Access to the CLIP model for text-based retrieval

Automatic aesthetic model version resolution requires the
corresponding local checkpoint.

Alternatively, an explicit model version can be supplied.

Qdrant local storage must not be opened simultaneously
by another independent process.

## 4. Usage

Run all commands from the repository root.

### Help

```bash
python scripts/recommend_images.py --help
```

### Text-based recommendation

```bash
python scripts/recommend_images.py --query "A beautiful mountain landscape" --target-scene landscape --top-k 5
```

### Indexed image recommendation

```bash
python scripts/recommend_images.py --image data/raw/images/1042.jpg --target-scene landscape --top-k 5
```

The image is identified using its SHA-256 asset identifier.
The image must already exist in the indexed collection.

This command does not ingest or index new images.

### Hybrid recommendation

```bash
python scripts/recommend_images.py --image data/raw/images/1042.jpg --query "A beautiful mountain landscape" --target-scene landscape --top-k 5 --candidate-k 20
```

### Ranking explanations

```bash
python scripts/recommend_images.py --image data/raw/images/1042.jpg --query "A beautiful mountain landscape" --target-scene landscape --explain
```

### Metadata filtering

```bash
python scripts/recommend_images.py --query "A beautiful mountain landscape" --image-format JPEG --orientation square --max-file-size-bytes 12737
```

### Confidence-weighted scene matching

```bash
python scripts/recommend_images.py --query "A beautiful mountain landscape" --target-scene landscape --context-mode confidence_weighted
```

### Missing prediction policy

```bash
python scripts/recommend_images.py --query "A beautiful mountain landscape" --missing-policy redistribute
```

### Explicit model version

```bash
python scripts/recommend_images.py --query "A beautiful mountain landscape" --model-version "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
```

### JSON output

```bash
python scripts/recommend_images.py --query "A beautiful mountain landscape" --target-scene landscape --json
```

### Save JSON report

```bash
python scripts/recommend_images.py --query "A beautiful mountain landscape" --target-scene landscape --json --output outputs/recommendation_cli_demo.json
```

## 5. Default Recommendation Configuration

| Parameter | Default |
|---|---|
| Final result count | 5 |
| Candidate count | 20 |
| Retrieval weight | 0.60 |
| Aesthetic weight | 0.25 |
| Context weight | 0.15 |
| Context matching mode | exact |
| Missing prediction policy | retrieval_only |
| Aesthetic model | scene-aware-vit |
| Exclude query asset | True |

Ranking weights are normalized over the active criteria.

When no target scene is specified, the context criterion
is inactive.

Scene compatibility is a soft ranking criterion rather
than a mandatory metadata filter.

## 6. Output

Each recommendation contains:

- Asset identifier and filename
- Original retrieval rank
- Final recommendation rank
- Retrieval fusion score
- Predicted aesthetic score
- Predicted scene and confidence
- Aesthetic model provenance
- Normalized ranking components
- Effective ranking weights
- Individual score contributions
- Final recommendation score
- Human-readable ranking explanations

The response also includes candidate counts, prediction
availability, excluded candidates, and engine latency.

## 7. Missing Prediction Policies

### retrieval_only

Falls back to retrieval-based ranking when required
aesthetic or context information is unavailable,
provided retrieval has a positive requested weight.

### redistribute

Redistributes ranking weights across the available
active criteria.

### exclude

Excludes candidates with missing required ranking
information.

Missing-data policies may affect score comparability
between candidates and should be evaluated carefully.

## 8. Exit Codes

| Exit code | Meaning |
|---:|---|
| 0 | Successful execution, including empty results |
| 1 | Runtime or resource-related error |
| 2 | Invalid arguments or request validation error |

## 9. Integration Evaluation

The CLI was evaluated using independent Python subprocesses
and real PostgreSQL and Qdrant storage.

### Evaluation dataset

| Resource | Count |
|---|---:|
| Images | 20 |
| DINOv2 embeddings | 20 |
| CLIP embeddings | 20 |
| Aesthetic predictions | 20 |
| Attribute predictions | 220 |

### Functional results

| Experiment | Candidates | Results | Status |
|---|---:|---:|---|
| Text-only | 20 | 5 | Passed |
| Image-only | 19 | 5 | Passed |
| Hybrid | 19 | 5 | Passed |
| Include query asset | 20 | 5 | Passed |
| Metadata filtering | 10 | 5 | Passed |
| Empty filter | 0 | 0 | Passed |
| Missing: retrieval_only | 19 | 5 | Passed |
| Missing: redistribute | 19 | 5 | Passed |
| Missing: exclude | 19 | 0 | Passed |
| JSON file output | 19 | 5 | Passed |
| Invalid top-k | N/A | N/A | Passed |
| Invalid scene | N/A | N/A | Passed |
| Missing query | N/A | N/A | Passed |
| Unknown indexed asset | N/A | N/A | Passed |
| Missing image file | N/A | N/A | Passed |

All 15 real integration experiments passed.

Database row counts were unchanged after evaluation.

## 10. Performance Evaluation

Measurements were collected on a Windows CPU-only
development environment using four PyTorch threads.

Each experiment was executed in an independent
Python process.

| Scenario | Process latency (ms) | Engine latency (ms) |
|---|---:|---:|
| Text-only | 11250.32 | 6941.48 |
| Image-only | 3622.15 | 292.11 |
| Hybrid | 10182.83 | 6532.61 |
| Include self | 3520.40 | 183.30 |
| Metadata filtering | 10970.94 | 7155.39 |
| Empty filter | 3867.86 | 173.22 |
| Missing: retrieval_only | 10466.78 | 6860.01 |
| Missing: redistribute | 10257.59 | 6645.05 |
| Missing: exclude | 10436.33 | 6700.30 |
| JSON file output | 10187.09 | 6567.30 |

Process latency includes interpreter startup, imports,
resource initialization, request execution, output
generation, and process termination.

Engine latency measures the internally timed
recommendation pipeline.

Text-based scenarios incur cold CLIP initialization
overhead.

The previous warm-engine benchmark reported a mean
hybrid recommendation latency of approximately 16.93 ms
with four threads.

Cold CLI measurements and warm-engine measurements
represent different execution conditions and should
not be interpreted as directly comparable speedups.

## 11. Software Quality

| Quality metric | Result |
|---|---|
| CLI unit tests | 55 passed |
| CLI statement coverage | 99% |
| Real CLI integration experiments | 15 passed |
| Full regression suite with database tests | 648 passed |
| Standard regression suite | 611 passed, 37 skipped |
| Ruff linting | Passed |
| Ruff formatting | Passed |
| Git diff validation | Passed |

## 12. Reproducibility

### Unit tests

```bash
python -m pytest tests/test_recommendation_cli.py -v
```

### Coverage

```bash
python -m coverage run --source=scripts -m pytest tests/test_recommendation_cli.py -q
python -m coverage report --include="*recommend_images.py" -m
```

### Real integration evaluation

```bash
python scripts/evaluate_recommendation_cli.py
```

Generated reports:

- outputs/recommendation_cli_evaluation.json
- outputs/recommendation_cli_integration_demo.json

Generated reports are excluded from version control.

## 13. Limitations

- Integration evaluation uses a fixed 20-image dataset.
- CLI performance measurements are single executions
  per scenario rather than repeated latency benchmarks.
- Independent CLI processes incur model initialization
  and interpreter startup overhead.
- The evaluation verifies functional correctness rather
  than human-judged recommendation relevance.
- Statement coverage does not imply complete branch coverage.
- Unchanged database row counts do not establish that
  every stored field remained unchanged.
- Image-based CLI recommendation currently requires
  a previously indexed image.
- Persistent user profiles and attribute-level preferences
  are planned for a later development stage.

## 14. Next Development Stage

Expose the recommendation engine through a REST API
with shared application resources, validated requests,
structured responses, and consistent error handling.

The API will subsequently be evaluated using unit tests,
integration tests, and repeated HTTP latency benchmarks.
