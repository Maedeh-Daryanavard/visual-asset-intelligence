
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