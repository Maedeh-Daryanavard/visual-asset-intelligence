# Incremental Evaluation Pipeline

## Overview

The Visual Asset Intelligence platform provides a reproducible, manifest-driven pipeline for preparing evaluation datasets, extracting multimodal embeddings, indexing visual assets, synchronizing relational metadata, and generating scene-aware aesthetic predictions.

The pipeline supports incremental processing to avoid unnecessary model inference when previously processed assets are available.

## Architecture

```mermaid
flowchart TD
    A[Verified Dataset Manifest] --> B[Manifest-based Ingestion]
    B --> C[DINOv2 Embedding Extraction]
    B --> D[CLIP Embedding Extraction]
    C <--> E[Version-aware Embedding Cache]
    D <--> E
    C --> F[Qdrant Vector Store]
    D --> F
    F --> G[PostgreSQL Metadata Synchronization]
    G --> H[Scene-aware IAQA Prediction]
    H --> I[Evaluation-ready Dataset]
```

## Dataset Preparation

Two evaluation manifests were used:

| Dataset | Images | Purpose |
|---|---:|---|
| Stratified pilot | 100 | Pipeline validation |
| Content-safe test subset | 872 | Comprehensive evaluation |

The evaluation subset excludes identified exact-content overlaps with the available training and validation annotations.

Manifest verification checks image fingerprints, annotation fingerprints, asset identities, and dataset consistency.

## Incremental Processing

The embedding cache is organized by model configuration fingerprints and image content identifiers.

Cache fingerprints incorporate:

- Model identity and weights
- Model configuration
- Image processor configuration
- Embedding implementation
- Image preprocessing implementation
- Relevant dependency versions
- Execution device
- Embedding dimensionality

Cached vectors are validated for dimensionality, finite values, normalization, and checksum consistency.

Invalid cache entries are treated as cache misses.

Scene-aware aesthetic predictions are reused when an existing prediction is available for the same asset and IAQA model version.

## Evaluation Environment Isolation

The evaluation pipeline uses dedicated storage resources.

| Resource | Location |
|---|---|
| Evaluation database | `visual_asset_intelligence_evaluation` |
| Evaluation vector store | `outputs/evaluation/vector_store` |
| DINOv2 cache | `outputs/evaluation/cache/dinov2` |
| CLIP cache | `outputs/evaluation/cache/clip` |
| Pilot outputs | `outputs/evaluation/pilot_100` |
| Full evaluation outputs | `outputs/evaluation/test_872` |

The main application database remains separate from the evaluation environment.

## Execution

Run the pilot pipeline:

```powershell
python -m scripts.prepare_evaluation_pipeline --manifest data/manifests/test_stratified_100.json --run-name pilot_100 --threads 4 --batch-size 4
```

Run the full evaluation pipeline:

```powershell
python -m scripts.prepare_evaluation_pipeline --manifest data/manifests/test_content_safe_872.json --run-name test_872 --threads 4 --batch-size 4
```

Local model checkpoints, dataset files, configured database credentials, and initialized database schemas are required.

The pipeline generates execution reports containing manifest identifiers, stage status, storage configuration, and processing times.

## Experimental Environment

- Operating system: Windows
- Processor: Intel Core i7-1165G7
- Memory: approximately 16 GB
- Execution device: CPU
- PyTorch threads: 4
- Embedding batch size: 4
- Python: 3.12.2
- PyTorch: 2.15.0+cpu
- Transformers: 4.57.6
- NumPy: 2.5.4
- Pillow: 12.3.0

## Incremental Processing Results

The evaluation dataset was expanded from 100 to 872 images.

| Component | Reused | Newly processed | Total |
|---|---:|---:|---:|
| DINOv2 embeddings | 100 | 772 | 872 |
| CLIP embeddings | 100 | 772 | 872 |
| IAQA predictions | 100 | 772 | 872 |

The reuse rate was 11.47% for each component.

A total of 200 embedding vectors and 100 aesthetic predictions were reused.

## Processing Performance

The full evaluation pipeline completed in 483.19 seconds.

| Pipeline stage | Time (s) |
|---|---:|
| Manifest ingestion | 1.97 |
| DINOv2 embedding extraction | 64.55 |
| CLIP embedding extraction | 55.86 |
| DINOv2 indexing | 3.21 |
| CLIP indexing | 3.35 |
| DINOv2 metadata synchronization | 3.25 |
| CLIP metadata synchronization | 3.06 |
| Scene-aware IAQA prediction | 346.84 |
| **Total pipeline execution** | **483.19** |

Scene-aware IAQA accounted for approximately 71.8% of the total execution time, identifying aesthetic inference as the primary computational bottleneck in this workload.

The reported timings include pipeline orchestration and model initialization overhead. They represent a measured incremental execution rather than a fully cold-start benchmark.

## Data Integrity Results

| Validation target | Expected | Observed |
|---|---:|---:|
| Unique evaluation assets | 872 | 872 |
| DINOv2 vectors | 872 | 872 |
| CLIP vectors | 872 | 872 |
| PostgreSQL embedding records | 1,744 | 1,744 |
| Aesthetic predictions | 872 | 872 |
| Attribute predictions | 9,592 | 9,592 |
| Incomplete predictions | 0 | 0 |
| Failed IAQA predictions | 0 | 0 |

Additional validation confirmed:

- Manifest-aligned embedding order
- Correct embedding dimensions
- Finite and normalized vectors
- Consistent asset identifiers across storage systems
- Complete attribute prediction coverage
- Consistent IAQA model version
- Main database isolation

## Model Provenance

| Model | Identifier | Output |
|---|---|---|
| DINOv2 | `facebook/dinov2-small` | 384-dimensional embedding |
| CLIP | `openai/clip-vit-base-patch32` | 512-dimensional embedding |
| Scene-aware IAQA | `scene-aware-vit` | Overall score and 11 attributes |

IAQA checkpoint identifier:

`sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe`

Detailed embedding model fingerprints and extraction configurations are recorded in the generated extraction reports.

## Limitations and Future Improvements

- Model initialization remains necessary during embedding cache reuse.
- Concurrent pipeline execution and interrupted-run recovery require additional validation.
- PostgreSQL and Qdrant synchronization does not provide a distributed atomic transaction.
- Shared evaluation storage accumulates indexed assets; running a smaller manifest does not automatically remove previously indexed assets.
- Embedding configuration fingerprints are not yet enforced as collection-level version constraints.
- IAQA prediction reuse currently depends on the aesthetic checkpoint version rather than a complete fingerprint of all upstream components.
- Exact-content overlap checks do not guarantee the absence of perceptually similar images or historical training leakage.
- Data integrity and processing success do not establish recommendation relevance or predictive accuracy.

## Next Steps

The prepared evaluation dataset will support:

- Visual and semantic retrieval evaluation
- Hybrid retrieval comparison
- Aesthetic-aware recommendation evaluation
- Context-aware ranking analysis
- Preference-aware ranking analysis
- Ablation studies
- Robustness and performance benchmarking

Independent reference annotations and relevance judgments will be used where available to distinguish predictive quality from system-generated ranking scores.