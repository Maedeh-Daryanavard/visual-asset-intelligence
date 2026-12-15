
# Visual Asset Intelligence

An explainable, context-aware multimodal AI platform for visual asset retrieval, recommendation, and intelligent decision-making.

## Overview

Visual Asset Intelligence aims to transform unstructured image collections into searchable and actionable visual knowledge using computer vision, multimodal AI, structured data analytics, and explainable recommendation systems.

The project builds on research in scene-aware image aesthetic quality assessment, adaptive deep learning, and computationally efficient AI models, extending these concepts toward production-oriented AI applications.
## Visual Search Demo

![Visual Asset Intelligence Dashboard](docs/images/visual-search-demo.png)

## Project Objectives

- Visual similarity search using pretrained vision models.
- Context-aware image analysis and recommendation.
- Multimodal retrieval and natural language interaction.
- Explainable AI and counterfactual visual analysis.
- AI-driven reasoning over structured and unstructured data.
- Efficient model serving and performance monitoring.
- Reproducible, containerized, and cloud-ready deployment.

## Current Features

- Modular Python package architecture.
- FastAPI backend with root and health-check endpoints.
- Interactive API documentation using Swagger UI.
- Automated API testing with Pytest.
- Code quality and formatting checks using Ruff.
- Continuous integration using GitHub Actions.
- Docker image builds and container smoke testing.
- API readiness checks and retry mechanisms.
- Native Python development without requiring local Docker installation.
- Automated dependency version management using Dependabot.
- Image ingestion and validation pipeline.
- Corrupted image detection and file safety checks.
- SHA-256-based exact duplicate detection.
- Structured image metadata extraction using Pydantic.
- Command-line batch image ingestion.
- Automated image ingestion tests.
- Self-supervised visual representation extraction using DINOv2.
- Pretrained ViT-S/14 foundation model integration.
- L2-normalized 384-dimensional visual embeddings.
- CPU-based batch inference.
- Inference latency, throughput, and memory benchmarking.
- Automated visual embedding pipeline tests.
- Persistent vector storage using Qdrant.
- Deterministic asset identifiers and idempotent indexing.
- Cosine similarity-based visual retrieval.
- Top-K image search with metadata filtering.
- REST API endpoints for visual similarity search.
- Retrieval correctness and query latency evaluation.
- Automated vector database and retrieval tests.
- Visual similarity search using newly uploaded images.
- Lazy-loaded DINOv2 model serving.
- Interactive Streamlit dashboard.
- Configurable Top-K retrieval and similarity thresholds.
- Secure local image thumbnail endpoints.
- Independent frontend and backend architecture.
- PostgreSQL-based structured metadata storage.
- SQLAlchemy ORM and repository-based data access.
- Environment-based database configuration.
- Version-controlled database migrations using Alembic.
- Idempotent metadata synchronization with Qdrant.
- PostgreSQL integration tests using GitHub Actions.
- Hybrid multimodal retrieval using DINOv2 and CLIP
- Weighted Reciprocal Rank Fusion (RRF)
- PostgreSQL-based metadata filtering
- Indexed and uploaded image search
- Configurable visual and semantic retrieval weights
- Interpretable rank-fusion contributions
- Early-exit optimization for empty candidate sets
- CPU latency and ranking sensitivity benchmarks
- PostgreSQL and Qdrant integration testing
### Multimodal Visual Intelligence

- CLIP-based image and text embedding extraction.
- Shared 512-dimensional multimodal representation space.
- Reusable embedding pipeline supporting DINOv2 and CLIP.
- Independent Qdrant collections for visual and multimodal embeddings.
- Deterministic asset identifiers across embedding models.
- Idempotent vector indexing and metadata validation.
- Initial text-to-image retrieval through a command-line demonstration.
- CPU inference benchmarking across thread counts and batch sizes.
- Automated unit and vector database integration tests.

### Aesthetic Intelligence

- Pretrained scene-aware image aesthetic assessment.
- ResNet-18 scene classification across 10 categories.
- DINOv2-based multi-task aesthetic prediction.
- Overall aesthetic score and 11 attribute predictions.
- Scene-conditioned prediction architecture.
- Test-time augmentation and score calibration.
- Lazy model loading and cached inference.
- PostgreSQL prediction persistence and history.
- Checkpoint-based model version identification.
- REST API endpoints for aesthetic analysis.
- Interactive Streamlit aesthetic dashboard.
- CPU inference benchmarking.
- Automated unit, API, and database tests.
## Aesthetic Intelligence API

| Method | Endpoint | Description |
|---|---|---|
| GET | /aesthetics/model-info | Model configuration |
| POST | /aesthetics/predict | Analyze uploaded image |
| POST | /aesthetics/predict/{asset_id} | Analyze registered asset |
| GET | /aesthetics/results/{asset_id} | Retrieve stored prediction |
| GET | /aesthetics/stats | Prediction statistics |
### Semantic Text-to-Image Retrieval

- Natural-language image retrieval using CLIP ViT-B/32.
- Persistent 512-dimensional CLIP embeddings.
- Shared Qdrant client for DINOv2 and CLIP collections.
- Lazy model loading and thread-safe inference.
- REST API with query validation, top-k retrieval, and similarity filtering.
- PostgreSQL integration for multimodal embedding metadata.
- CPU performance benchmarking with end-to-end HTTP latency measurements.
- Automated unit and integration testing.

## Hybrid Multimodal Retrieval

Combine visual similarity, semantic relevance, and
structured metadata filtering in a single retrieval
pipeline.

### Indexed Image and Text Search

```bash
python scripts/search_hybrid.py --image data/raw/images/1042.jpg --query "A beautiful mountain landscape" --visual-weight 0.5 --semantic-weight 0.5 --top-k 5
```

### Uploaded Image and Text Search

```bash
python scripts/search_uploaded_hybrid.py --image data/queries/modified_1042.png --query "A beautiful mountain landscape" --top-k 5
```

### Hybrid Search with Metadata Filters

```bash
python scripts/search_hybrid.py --query "A beautiful mountain landscape" --orientation square --image-format JPEG --min-width 200 --top-k 5
```

The example image paths refer to local benchmark
assets and can be replaced with suitable images.

Indexed image queries require an existing
DINOv2 embedding in Qdrant.

Metadata filtering requires PostgreSQL to be
configured and synchronized.

### REST API

- `GET /retrieval/hybrid-stats`
- `POST /retrieval/search-hybrid`
- `POST /retrieval/search-hybrid-by-image`

### Performance Highlights

Local CPU benchmark with 20 indexed assets
and four CPU threads:

| Retrieval scenario | Mean HTTP latency |
|---|---:|
| Indexed visual | 2.70 ms |
| Text-only | 15.58 ms |
| Indexed hybrid | 18.18 ms |
| Uploaded hybrid | 99.81 ms |
| Filtered uploaded hybrid | 103.23 ms |

The benchmark measured 1,200 warm requests
across three CPU thread configurations.

All evaluated scenarios achieved 100% repeated
ranking stability within each configuration.

These results describe a local development
benchmark, not production-scale capacity.
### Context-Aware Recommendation Documentation

- [Recommendation Engine](docs/recommendation_engine.md) — architecture, ranking methodology, context matching, missing-prediction policies, and explanations.
- [Recommendation CLI](docs/recommendation_cli.md) — command-line usage and configuration.
- [Recommendation Testing](docs/recommendation_testing.md) — unit, integration, API, database, and concurrency testing.
- [Recommendation API Benchmark](docs/recommendation_api_benchmark.md) — cold-start latency, throughput, CPU efficiency, memory consumption, and scalability evaluation.


- [Hybrid Retrieval Architecture](docs/hybrid_retrieval.md)
- [Performance Benchmarks](docs/benchmarks.md)

### Aesthetic Intelligence Dashboard

![Aesthetic Intelligence Dashboard](docs/images/aesthetic-intelligence-demo.png)

## Optional IAQA Model Setup

Install the required dependencies:

    python -m pip install -e ".[vision,iaqa,database,retrieval,dashboard]"

Configure the local environment using `.env.example`.

The research checkpoints must be obtained separately
and placed in the configured local checkpoint paths.

Enable the service by setting:

    VAI_IAQA_ENABLED=true

The IAQA service is disabled by default when
research checkpoints are unavailable.


## Technology Stack
| Image Processing and Data Validation | Pillow, Pydantic |
### Currently Implemented

| Category | Technologies |
|---|---|
| Programming | Python |
| API Development | FastAPI, Uvicorn, Swagger UI |
| Automated Testing | Pytest, HTTPX |
| Code Quality | Ruff |
| Version Control | Git, GitHub |
| Continuous Integration | GitHub Actions |
| Containerization | Docker |
| Dependency Management | Dependabot |
| Computer Vision | PyTorch, Torchvision, DINOv2 |
| Foundation Models | Hugging Face Transformers |
| Numerical Computing | NumPy |
| Performance Benchmarking | Psutil, Python |
| Vector Database | Qdrant |
| Visual Retrieval | Cosine Similarity, Top-K Search |
| Vector Indexing | Batch Upsert, UUID |
| Interactive Dashboard | Streamlit |
| API Communication | REST, Requests |
| Model Serving | Lazy Loading, CPU Inference |
| Relational Database | PostgreSQL |
| Object Relational Mapping | SQLAlchemy |
| Database Driver | Psycopg |
| Database Migrations | Alembic |
| Configuration Management | Pydantic Settings |

### Planned Technologies

| Category | Technologies |
|---|---|
| Computer Vision and Deep Learning | CLIP |
| Vector Database |
| Structured Data Management | PostgreSQL, SQLAlchemy |
| Multimodal AI and Reasoning | LLMs, VLMs, RAG |
| Explainable AI | SHAP, LIME, Counterfactual Explanations |
| Model Management and MLOps | MLflow |
| User Interface | Streamlit |
| Cloud Deployment | Microsoft Azure |

## Getting Started

### Requirements

- Python 3.11
- Git
- Docker (optional for local development)

### Local Installation

Clone the repository:

```bash
git clone https://github.com/Maedeh-Daryanavard/visual-asset-intelligence.git
cd visual-asset-intelligence
```

Create a virtual environment on Windows:

```powershell
py -3.11 -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run the application:

```bash
python -m uvicorn visual_asset_intelligence.main:app --reload
```

The API is available at:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Application information |
| `/health` | GET | Service health check |
| `/docs` | GET | Interactive API documentation |
| GET | `/retrieval/semantic-stats` | CLIP collection and runtime statistics |
| POST | `/retrieval/search-by-text` | Natural-language image retrieval |
## Image Ingestion

Place local images inside:

`data/raw/images/`

Run the image ingestion pipeline:

```bash
python scripts/ingest_images.py
```

Alternatively, specify custom input and output paths:

```bash
python scripts/ingest_images.py --input-dir data/raw/images --output outputs/image_metadata.json
```

The pipeline validates images, extracts structured metadata, detects exact duplicate files using SHA-256, and skips corrupted images.

Datasets and generated metadata are excluded from version control.

## Visual Embedding Extraction

The platform uses a pretrained DINOv2 ViT-S/14 model to
extract normalized 384-dimensional visual embeddings.

### Install Computer Vision Dependencies

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,vision]"
```

### Extract Visual Embeddings

```bash
python scripts/extract_embeddings.py --batch-size 4
```

Embeddings and associated metadata are saved to:

- `outputs/embeddings/vectors.npy`
- `outputs/embeddings/metadata.json`

The model is downloaded automatically during its first use.

### Recommendation API Performance

Evaluated on an Intel Core i7 CPU without GPU acceleration.

| Metric | Result |
|---|---:|
| Measured HTTP requests | 12,000 |
| Benchmark configurations | 75 |
| Request success rate | 100% |
| Ordered ranking stability | 100% |
| Indexed recommendation latency | 5.74 ms |
| Text recommendation latency | 20.65 ms |
| Hybrid recommendation latency | 23.30 ms |
| Maximum indexed throughput | 256.76 requests/s |
| Maximum text throughput | 52.62 requests/s |
| Maximum hybrid throughput | 49.00 requests/s |
| Maximum sampled server RSS | 637.44 MiB |

Latency values represent mean sequential HTTP latency using four PyTorch intra-op threads. Maximum throughput values are obtained from workload-specific thread and concurrency configurations.

Experiments use 20 indexed assets, offline aesthetic predictions, and a single API worker.

See the [Recommendation API Performance Evaluation](docs/recommendation_api_benchmark.md) for experimental methodology, CPU efficiency, cold-start behavior, concurrency analysis, reproducibility instructions, and limitations.

## Visual Similarity Search

The platform uses Qdrant to store and retrieve
384-dimensional DINOv2 visual embeddings.

### Install Retrieval Dependencies

```bash
python -m pip install -e ".[dev,retrieval]"
```

### Index Extracted Embeddings

```bash
python scripts/index_embeddings.py
```

### Search Similar Images

```bash
python scripts/search_images.py --image path/to/image.jpg --top-k 5
```

The query image must already be indexed.

### Retrieval API

```bash
python -m uvicorn visual_asset_intelligence.main:app
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

| Method | Endpoint | Description |
|---|---|---|
| GET | /retrieval/stats | Vector database statistics |
| POST | /retrieval/search | Visual similarity search |

### Retrieval Evaluation

```bash
python benchmarks/evaluate_retrieval.py --top-k 5 --num-queries 20
```

The evaluation measures agreement with exact cosine
similarity search, query latency, and throughput.

Qdrant runs in persistent local mode. Docker is not
required for local development.

Only one process should access the local database
directory at a time.

## Interactive Visual Search Dashboard

Install the required dependencies:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,vision,retrieval,dashboard]"
```

Start the backend:

```bash
python -m uvicorn visual_asset_intelligence.main:app
```

In a separate terminal, start the dashboard:

```bash
python -m streamlit run frontend/app.py
```

Open http://localhost:8501.

The dashboard supports:

- Uploading new query images.
- Visual similarity search.
- Configurable Top-K retrieval.
- Similarity threshold filtering.
- Retrieved image previews.
- Asset metadata inspection.
- Backend and database status monitoring.

The frontend communicates with the backend through REST APIs.
The DINOv2 model is loaded lazily during the first image search.

### CLIP Multimodal Embeddings

Extract CLIP embeddings:

```bash
python scripts/extract_clip_embeddings.py --threads 8 --batch-size 4
```

Index CLIP embeddings:

```bash
python scripts/index_clip_embeddings.py
```

Inspect vector database collections:

```bash
python scripts/inspect_vector_database.py
```

Run text-to-image retrieval:

```bash
python scripts/demo_text_search.py --query "A beautiful mountain landscape" --top-k 5
```

Benchmark CPU inference:

```bash
python benchmarks/benchmark_clip.py --threads 8 --batch-size 4 --num-images 20
```

### Preliminary CPU Performance

| Metric | Result |
|---|---:|
| Mean image encoding latency | 55.38 ms |
| Mean text encoding latency | 11.07 ms |
| Batch image throughput | 30.46 images/s |
| Sampled process RSS | 880.45 MiB |

Measured using 8 CPU threads and a batch size of 4 on a local 20-image benchmark.

See [Benchmark Documentation](docs/benchmarks.md) for experimental details and limitations.
## Structured Metadata Storage

The platform uses PostgreSQL to manage structured
visual asset metadata, while Qdrant stores visual
embeddings and supports similarity search.

### Database Setup

1. Install PostgreSQL.
2. Create a dedicated database and application user.
3. Copy `.env.example` to `.env`.
4. Configure the database credentials locally.

Install database dependencies:

```bash
python -m pip install -e ".[dev,database,retrieval]"
```

Apply database migrations:

```bash
python -m alembic upgrade head
```

Synchronize image metadata:

```bash
python scripts/sync_metadata.py
```

PostgreSQL stores structured image metadata and
embedding registration records.

Qdrant remains responsible for vector storage
and similarity-based retrieval.

Database credentials must never be committed
to the repository.

## Automated Testing

Run the automated test suite:

```bash
python -m pytest -v
```


## Code Quality

Run linting and formatting checks:

```bash
python -m ruff check .
python -m ruff format --check .
```

Apply automatic formatting:

```bash
python -m ruff format .
```


### Text-to-Image Retrieval

Start the API:

```bash
python -m uvicorn visual_asset_intelligence.main:app
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/retrieval/search-by-text \
  -H "Content-Type: application/json" \
  -d '{"query":"A beautiful mountain landscape","top_k":5}'
```

### CLI Usage

Stop the API before accessing the local Qdrant storage
from a separate process.

```bash
python scripts/search_by_text.py \
  --query "A beautiful mountain landscape" \
  --top-k 5
```

### PostgreSQL Synchronization

```bash
python scripts/sync_clip_metadata.py
```

### Semantic API Benchmark

Start the API with four CPU threads:

```bash
python -c "import torch; torch.set_num_threads(4); import uvicorn; uvicorn.run('visual_asset_intelligence.main:app', host='127.0.0.1', port=8000)"
```

Run the benchmark from a separate terminal:

```bash
python benchmarks/benchmark_semantic_api.py --num-requests 50 --warmup 5
```

The API achieved a preliminary mean HTTP latency of
18.04 ms and approximately 55 sequential requests per
second using four CPU threads and 20 indexed images.

See `docs/benchmarks.md` for experimental details.

## Documentation

- [IAQA Model Card](docs/iaqa_model_card.md)
- [Benchmark Results](docs/benchmarks.md)
- [Research Reproducibility](docs/iaqa_reproducibility.md)

## Continuous Integration

GitHub Actions automatically performs:

- Dependency installation.
- Code quality and formatting checks.
- Automated API testing.
- Docker image builds.
- Container startup and readiness checks.
- API endpoint smoke testing.
- Container status and log inspection.

The CI workflow runs in a Linux environment, independently of the local development operating system.

## Containerization

The project includes a Dockerfile for reproducible container-based execution.

Local development does not require Docker Desktop. Docker builds and container smoke tests are performed in the GitHub Actions Linux environment.

For environments with Docker installed, build the image:

```bash
docker build -t visual-asset-intelligence:0.1.0 .
```

Start the container:

```bash
docker run --name vai-api -d -p 127.0.0.1:8000:8000 visual-asset-intelligence:0.1.0
```

API documentation is available at:

http://localhost:8000/docs

Stop and remove the container:

```bash
docker stop vai-api
docker rm vai-api
```


## Development Roadmap

- [x] PostgreSQL integration
- [x] Relational database design
- [x] SQLAlchemy ORM
- [x] Alembic migrations
- [x] Metadata synchronization
- [x] Scene-aware IAQA model integration
- [x] Overall aesthetic score prediction
- [x] Aesthetic attribute prediction
- [x] Scene classification
- [x] CLIP multimodal embeddings
- [x] Text-to-image retrieval
- [x] Hybrid multimodal retrieval
- [ ] Context-aware recommendation
- [ ] User preference-based ranking
- [ ] Recommendation evaluation
- [ ] Dashboard extension
- [ ] Release v0.2.0

## Project Status

**Phase 0 - Software Engineering Foundation: Completed**

The project now includes a modular Python architecture, a functional FastAPI backend, automated API testing, code quality checks, continuous integration, CI-based Docker container validation, and automated dependency management.

The next development phase focuses on image ingestion, visual embedding extraction, vector databases, and similarity-based image retrieval.

Local development does not require Docker Desktop.
## Project Status

**Phase 1 - Visual Retrieval MVP: Completed**

The platform supports validated image ingestion,
self-supervised visual representation extraction,
persistent vector storage, similarity-based image
retrieval, metadata filtering, REST API access,
and performance evaluation.

The next development phase focuses on scene-aware
image aesthetic assessment, multimodal retrieval,
and context-aware recommendation.

### Phase 2 — Context-Aware Recommendation

- [x] PostgreSQL integration
- [x] SQLAlchemy ORM and Alembic migrations
- [x] Structured metadata synchronization
- [x] Scene-aware IAQA model integration
- [x] Overall aesthetic score prediction
- [x] Aesthetic attribute prediction
- [x] Scene classification
- [x] Aesthetic REST API
- [x] Aesthetic dashboard
- [x] CPU inference benchmarking
- [ ] CLIP multimodal embeddings
- [ ] Text-to-image retrieval
- [ ] Hybrid retrieval
- [ ] Context-aware recommendation
- [ ] User preference-based ranking
- [ ] Recommendation evaluation
- [ ] Release v0.2.0

## Author

**Maedeh Daryanavard Chounchenani**

AI Researcher | Computer Vision | Machine Learning | Applied AI

## License

The source code of this project is licensed under the MIT License.

Third-party models, datasets, and other external resources remain subject to their respective licenses and usage restrictions.

See the [LICENSE](LICENSE) file for details.

