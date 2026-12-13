
# Hybrid Multimodal Retrieval

## Overview

The hybrid retrieval engine combines visual similarity,
semantic similarity, and structured metadata filtering
within a unified image retrieval pipeline.

The system supports:

- Indexed image-to-image retrieval
- Text-to-image retrieval
- Uploaded image retrieval
- Combined image and text queries
- PostgreSQL-based metadata filtering
- Weighted Reciprocal Rank Fusion (RRF)
- Configurable retrieval preferences
- Explainable ranking contributions
- CPU-based inference

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Hybrid Search Engine]

    B --> C[Indexed Image]
    B --> D[Uploaded Image]
    B --> E[Text Query]
    B --> F[Metadata Filters]

    C --> G[Stored DINOv2 Embedding]
    D --> H[DINOv2 Encoder]
    E --> I[CLIP Text Encoder]

    F --> J[PostgreSQL]
    J --> K[Eligible Asset IDs]

    G --> L[Qdrant Visual Collection]
    H --> L
    I --> M[Qdrant Semantic Collection]

    K --> L
    K --> M

    L --> N[Weighted RRF]
    M --> N

    N --> O[Ranked Results]
    O --> P[FastAPI Response]
```

## Retrieval Components

| Component | Technology |
|---|---|
| Visual representation | DINOv2 |
| Semantic representation | CLIP |
| Visual embedding dimension | 384 |
| Semantic embedding dimension | 512 |
| Vector database | Qdrant |
| Structured metadata | PostgreSQL |
| ORM | SQLAlchemy |
| Rank fusion | Weighted RRF |
| REST API | FastAPI |
| Inference framework | PyTorch |

DINOv2 and CLIP embeddings are stored in separate
Qdrant collections because their dimensions and
representation spaces differ.

Both collections use a shared Qdrant client.

## Weighted Reciprocal Rank Fusion

The engine combines ranked retrieval results rather
than directly combining raw cosine similarity scores.

For an asset d:

RRF(d) = w_v / (k + r_v(d)) + w_s / (k + r_s(d))

Where:

- w_v: normalized visual retrieval weight
- w_s: normalized semantic retrieval weight
- r_v(d): visual retrieval rank
- r_s(d): semantic retrieval rank
- k: rank smoothing parameter

An asset absent from a retrieval branch receives
zero contribution from that branch.

The engine exposes individual ranking contributions
to make the fusion process interpretable.

## Metadata Filtering

PostgreSQL filters restrict the eligible candidate
assets before vector retrieval.

Supported filters include:

- Minimum and maximum image width
- Minimum and maximum image height
- Image format
- Landscape, portrait, or square orientation
- Minimum and maximum aspect ratio
- Maximum file size

Multiple filters are combined using AND conditions.

When no eligible assets exist, the engine skips
unnecessary neural-network inference and retrieval.

## Query Sources

### Indexed Image

The visual embedding is retrieved directly from
Qdrant using the indexed asset identifier.

### Uploaded Image

The uploaded image is validated and encoded using
DINOv2 when visual retrieval is enabled.

Uploaded query images are not automatically
registered as new assets.

### Text Query

CLIP encodes the text into the semantic embedding
space for text-to-image retrieval.

## Default Configuration

| Parameter | Value |
|---|---:|
| Visual weight | 0.5 |
| Semantic weight | 0.5 |
| Top K | 5 |
| Candidate K | 20 |
| RRF K | 60 |
| Recommended online CPU threads | 4 |

The CPU thread recommendation is based on local
benchmark experiments. It is not automatically
enforced by the retrieval runtime.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /retrieval/hybrid-stats | Collection statistics |
| POST | /retrieval/search-hybrid | Indexed or text search |
| POST | /retrieval/search-hybrid-by-image | Uploaded image search |

Interactive API documentation is available at:

http://127.0.0.1:8000/docs

## Ranking Interpretability

Each result exposes:

- Visual rank
- Semantic rank
- Visual similarity score
- Semantic similarity score
- Visual RRF contribution
- Semantic RRF contribution
- Final fusion score

These values explain the rank-fusion calculation.
They do not explain neural-network feature attribution
or establish human-perceived relevance.

## Performance

The local benchmark evaluated eight retrieval
scenarios using 2, 4, and 8 CPU threads.

A total of 1,200 warm requests were measured.

The recommended online configuration uses four
CPU threads.

See [Benchmark Results](benchmarks.md) for details.

## Testing

The implementation includes:

- Schema validation tests
- Weighted RRF unit tests
- Metadata filtering tests
- Uploaded image retrieval tests
- REST API tests
- PostgreSQL integration tests
- Database integrity tests
- Regression tests

Database integration tests use a dedicated
PostgreSQL test database, synthetic embeddings,
and in-memory Qdrant collections.

## Limitations

- The current benchmark collection contains 20 images.
- Ranking sensitivity is evaluated using a limited
  set of query examples.
- Human relevance annotations are not yet available.
- Sequential throughput does not represent
  concurrent production capacity.
- Qdrant local mode is intended for development.
- Authentication and production rate limiting
  are not yet implemented.
- Context-aware aesthetic reranking is planned
  for the next development stage.
