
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
