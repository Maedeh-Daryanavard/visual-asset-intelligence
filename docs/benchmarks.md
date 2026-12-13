
# Performance Benchmarks

## Experimental Environment

- Operating system: Windows
- Processor: Intel Core i7
- RAM: 16 GB
- Device: CPU
- Model: DINOv2 ViT-S/14
- Embedding dimension: 384
- Vector database: Qdrant Local Mode

<!-- ## DINOv2 Inference Performance

| CPU Threads | Mean Latency (ms) | P95 Latency (ms) | Images/s | Sampled RSS (MiB) |
|---|---:|---:|---:|---:|
| 2 | TBD | TBD | TBD | TBD |
| 4 | TBD | TBD | TBD | TBD |
| 8 | TBD | TBD | TBD | TBD |

## Vector Retrieval Performance

| Indexed Assets | Recall@5 vs Exact | Mean Latency (ms) | P95 Latency (ms) | Queries/s |
|---:|---:|---:|---:|---:|
| 20 | TBD | TBD | TBD | TBD |
| 100 | TBD | TBD | TBD | TBD |
| 500 | TBD | TBD | TBD | TBD | -->

## DINOv2 Inference Performance

| CPU Threads | Mean Latency (ms) | P95 Latency (ms) | Images/s | Sampled RSS (MiB) |
|---|---:|---:|---:|---:|
| 2 | 80.9929 | 94.3902 | 12.3468 | 421.87 |
| 4 | 69.2795 | 75.8546 | 14.4343 | 421.57 |
| 8 | 59.4678 | 74.1735 | 16.8158 | 426.36 |

## Vector Retrieval Performance

| Indexed Assets | Recall@5 vs Exact | Mean Latency (ms) | P95 Latency (ms) | Queries/s |
|---:|---:|---:|---:|---:|
| 20 | 1.0000 (100%) | 0.3649 | TBD | 2740.48 |
| 100 | TBD | TBD | TBD | TBD |
| 500 | TBD | TBD | TBD | TBD |

## Evaluation Notes

- DINOv2 inference does not require GPU acceleration.
- Retrieval recall measures agreement with exact
  cosine similarity search.
- Retrieval recall does not measure semantic relevance.
- Memory measurements represent sampled process RSS.
- Results depend on hardware, dataset size, software
  versions, and CPU thread configuration.
## CLIP Multimodal Embedding Benchmark

### Model Configuration

- Model: `openai/clip-vit-base-patch32`
- Architecture: ViT-B/32
- Embedding dimension: 512
- Device: CPU
- Precision: FP32
- Dataset: 20 unique images from the local AADB subset
- Similarity metric: Cosine similarity
- Framework: PyTorch and Hugging Face Transformers

### CPU Thread Comparison

Batch size was fixed at 4.

| Threads | Image latency (ms) | Text latency (ms) | Image P95 (ms) | Throughput (img/s) | Sampled RSS (MiB) |
|---:|---:|---:|---:|---:|---:|
| 2 | 75.14 | 12.35 | 80.63 | 18.30 | 880.32 |
| 4 | 65.42 | 11.90 | 70.85 | 22.78 | 878.43 |
| 8 | 55.38 | 11.07 | 71.88 | 30.46 | 880.45 |

### Batch Size Comparison

CPU thread count was fixed at 8.

| Batch size | Throughput (img/s) | Sampled RSS (MiB) |
|---:|---:|---:|
| 1 | 18.77 | 862.77 |
| 4 | 30.46 | 880.45 |
| 8 | 26.61 | 895.64 |

### Key Findings

- Increasing CPU threads from 2 to 8 reduced mean image latency by approximately 26.3%.
- Batch image throughput increased by approximately 66.4%.
- Eight threads and a batch size of four achieved the highest measured throughput of 30.46 images per second.
- Mean text encoding latency reached 11.07 ms.
- The highest-throughput configuration required approximately 880 MiB of sampled process RSS memory.
- Four threads achieved the lowest observed image P95 latency.

### Selected Local Configuration

- CPU threads: 8
- Batch size: 4
- Embedding dimension: 512

### Hardware Configuration
Name                                           NumberOfCores   NumberOfLogicalProcessors
----                                           -------------   -------------------------
11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz             4                         8
RAM (GiB): 15.69

### Limitations

These preliminary benchmarks were conducted on a small image subset using a single local CPU environment. Image decoding is excluded from the reported encoding latency, while model preprocessing is included. Memory consumption represents sampled process RSS rather than exact peak memory. Results may vary across hardware configurations, software versions, concurrent workloads, and repeated experiments.

## Semantic Text-to-Image REST API Benchmark

The semantic retrieval API was evaluated on a CPU-only Windows environment using CLIP ViT-B/32 and a local Qdrant collection containing 20 indexed images.

### Experimental Configuration

- Five natural-language queries
- One cold request per server configuration
- Five warm-up requests
- 50 measured sequential warm requests
- Top-k: 5
- HTTP REST API over localhost
- Concurrency: 1

### CPU Thread Comparison

| CPU Threads | Cold HTTP (ms) | Mean HTTP (ms) | P95 HTTP (ms) | Encoding (ms) | Retrieval (ms) | Requests/s |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 6954.23 | 26.65 | 45.97 | 22.43 | 1.19 | 37.38 |
| 4 | 6674.63 | 18.04 | 20.08 | 14.17 | 1.02 | 55.11 |
| 8 | 6840.47 | 22.65 | 29.97 | 17.71 | 1.27 | 43.91 |

### Findings

Four CPU threads achieved the best observed online retrieval performance, with a mean end-to-end HTTP latency of 18.04 ms, a P95 latency of 20.08 ms, and a sequential throughput of approximately 55 requests per second.

Compared with two threads, four threads reduced mean HTTP latency by 32.3% and P95 latency by 56.3%, while increasing sequential throughput by approximately 47.4%.

The optimal configuration differed from offline CLIP image embedding extraction, demonstrating the importance of workload-specific CPU resource optimization.

### Lazy Model Loading

An initial smoke test measured an internal service latency of 7815.61 ms for the cold request and 17.79 ms for the subsequent warm request.

This approximately 439-fold observed difference primarily reflects the elimination of repeated model initialization overhead rather than an improvement in the intrinsic computational speed of CLIP.

### Recommended CPU Configuration

| Workload | CPU Threads | Batch Size |
|---|---:|---:|
| Offline CLIP image extraction | 8 | 4 |
| Online semantic retrieval | 4 | 1 |

### Limitations

These preliminary results were obtained using a small collection of 20 images, localhost communication, and sequential requests. They do not establish production-scale throughput, concurrent-user capacity, or semantic retrieval accuracy.


## Hybrid Retrieval API Benchmark

### Experimental Setup

- Platform: Windows
- Execution device: CPU
- Indexed assets: 20
- Visual encoder: DINOv2-Small
- Semantic encoder: CLIP ViT-B/32
- Vector database: Qdrant Local
- Metadata database: PostgreSQL
- CPU thread configurations: 2, 4, and 8
- Warmup requests per scenario: 5
- Measured requests per scenario: 50
- Retrieval scenarios: 8
- Total measured warm requests: 1,200
- Top K: 5
- Candidate K: 20
- RRF K: 60

### Warm HTTP Latency

All values are reported in milliseconds.

| Scenario | 2 Threads | 4 Threads | 8 Threads |
|---|---:|---:|---:|
| Text-only | 23.93 | 15.58 | 16.16 |
| Indexed visual | 2.83 | 2.70 | 3.07 |
| Indexed hybrid | 17.30 | 18.18 | 24.99 |
| Uploaded visual | 103.75 | 100.35 | 82.59 |
| Uploaded hybrid | 132.58 | 99.81 | 104.75 |
| Indexed hybrid filtered | 18.96 | 17.92 | 21.29 |
| Uploaded hybrid filtered | 118.51 | 103.23 | 110.51 |
| Early exit | 12.70 | 13.01 | 13.97 |

### Recommended Online Configuration

Four CPU threads achieved the lowest mean latency
in five of the eight evaluated scenarios.

| Scenario | Mean (ms) | P95 (ms) | P99 (ms) | Req/s |
|---|---:|---:|---:|---:|
| Text-only | 15.58 | 18.13 | 18.70 | 64.14 |
| Indexed visual | 2.70 | 3.18 | 4.03 | 369.09 |
| Indexed hybrid | 18.18 | 21.50 | 54.17 | 54.94 |
| Uploaded visual | 100.35 | 164.61 | 205.63 | 9.96 |
| Uploaded hybrid | 99.81 | 111.10 | 112.64 | 10.02 |
| Indexed hybrid filtered | 17.92 | 20.64 | 21.91 | 55.77 |
| Uploaded hybrid filtered | 103.23 | 118.25 | 144.28 | 9.69 |
| Early exit | 13.01 | 15.11 | 17.95 | 76.77 |

### CPU Thread Optimization

Compared with two CPU threads, four CPU threads
reduced uploaded hybrid retrieval mean latency
by approximately 24.7% and P95 latency by 34.8%.

Sequential throughput increased from 7.54 to
10.02 requests per second.

### Cold-Start Observations

| CPU Threads | First Text Request (ms) | First Uploaded Visual Request (ms) |
|---|---:|---:|
| 2 | 6986.23 | 613.64 |
| 4 | 6580.97 | 518.18 |
| 8 | 6364.48 | 535.62 |

These measurements include lazy model initialization
and request processing.

The first uploaded visual request was executed
after the first text request, so the two measurements
do not represent identical process initialization
conditions.

### PostgreSQL Filtering Latency

| Threads | Indexed Hybrid (ms) | Uploaded Hybrid (ms) |
|---|---:|---:|
| 2 | 1.51 | 1.63 |
| 4 | 1.41 | 1.44 |
| 8 | 1.56 | 1.83 |

The measured warm metadata filtering overhead was
approximately 1.4 ms with four CPU threads.

### Ranking Stability

All measured warm scenarios achieved 100% exact
ranking agreement across repeated requests within
their respective benchmark configurations.

Ranking stability measures repeatability, not
retrieval relevance or recommendation accuracy.

## Hybrid Ranking Sensitivity

The sensitivity analysis evaluated:

- 22 visual-semantic weight configurations
- 8 candidate pool configurations
- 10 RRF smoothing configurations

The experiments covered indexed and uploaded
image queries.

### Weight Sensitivity

| Visual Weight | Indexed Top-1 | Uploaded Top-1 |
|---:|---|---|
| 0.0 | 34.jpg | 34.jpg |
| 0.2 | 34.jpg | 297.jpg |
| 0.5 | 197.jpg | 297.jpg |
| 0.7 | 197.jpg | 297.jpg |
| 0.8 | 126.jpg | 1042.jpg |
| 1.0 | 126.jpg | 1042.jpg |

The observed ranking changes demonstrate that
weighted rank fusion responds to visual and
semantic preference adjustments.

### Candidate Pool Sensitivity

Jaccard similarity relative to Candidate K = 20:

| Candidate K | Indexed | Uploaded |
|---:|---:|---:|
| 5 | 0.667 | 0.429 |
| 10 | 0.667 | 0.667 |
| 15 | 1.000 | 1.000 |
| 20 | 1.000 | 1.000 |

Candidate K = 15 reproduced the reference Top-5
ranking in both evaluated query cases.

Candidate K = 20 remains the default because
larger-scale validation is still required.

### RRF Parameter Sensitivity

Jaccard similarity relative to RRF K = 60:

| RRF K | Indexed | Uploaded |
|---:|---:|---:|
| 1 | 0.667 | 0.429 |
| 10 | 1.000 | 0.667 |
| 30 | 1.000 | 0.667 |
| 60 | 1.000 | 1.000 |
| 100 | 1.000 | 1.000 |

RRF K = 60 is retained as the default configuration.

### Reproducibility

Start the API with the desired CPU thread count:

```bash
python -c "import torch; torch.set_num_threads(4); import uvicorn; uvicorn.run('visual_asset_intelligence.main:app', host='127.0.0.1', port=8000)"
```

Run the benchmark in a separate terminal:

```bash
python benchmarks/benchmark_hybrid_api.py --threads 4 --warmup 5 --repetitions 50 --output outputs/benchmark_hybrid_api_threads_4.json
```

Restart the server before benchmarking another
CPU thread configuration.

After generating reports for 2, 4, and 8 threads:

```bash
python scripts/compare_hybrid_benchmarks.py
```

Stop the API before running the direct Qdrant
ranking sensitivity evaluation:

```bash
python benchmarks/evaluate_hybrid_ranking.py --threads 4
python scripts/compare_hybrid_rankings.py
```

The benchmark requires the indexed assets and
query images specified by the scripts.

Use the --help option to configure alternative
local image paths.

### Benchmark Limitations

These experiments use a small local collection
and sequential requests on a single CPU machine.

The results do not establish production-scale
capacity, concurrent throughput, or retrieval
accuracy.

Ranking sensitivity experiments do not use
human relevance judgments.

P99 estimates are preliminary because each
scenario contains only 50 measured requests.
