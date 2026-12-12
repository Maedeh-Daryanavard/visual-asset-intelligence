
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