# Recommendation API — Performance Evaluation

## 1. Overview

This benchmark evaluates the computational performance, resource consumption, concurrency behavior, and ranking consistency of the context-aware recommendation REST API.

The recommendation pipeline integrates DINOv2-based visual retrieval, CLIP-based semantic retrieval, reciprocal rank fusion, PostgreSQL-backed aesthetic predictions, scene-aware reranking, and ranking explanations.

Aesthetic predictions are computed offline, avoiding expensive IAQA inference during online recommendation.

## 2. Experimental Environment

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Processor | Intel Core i7-1165G7 |
| Physical cores | 4 |
| Logical processors | 8 |
| System memory | 16 GB |
| Accelerator | CPU only |
| Python | 3.12.2 |
| PyTorch | 2.15.0+cpu |
| API server | FastAPI / Uvicorn |
| Server workers | 1 |
| Vector database | Qdrant local mode |
| Relational database | PostgreSQL |
| Intra-op threads | 2, 4, 8 |
| Inter-op threads | 4 |
| Resource sampling interval | 100 ms |

## 3. Benchmark Methodology

The evaluation uses 20 indexed visual assets, 40 multimodal embeddings, 20 stored aesthetic predictions, and 220 aesthetic attribute predictions.

The benchmark includes ten sequential scenarios and three concurrent recommendation workloads.

| Experiment | Configurations | Measured requests |
|---|---:|---:|
| Sequential HTTP requests | 30 | 3,000 |
| Concurrent HTTP requests | 45 | 9,000 |
| Total | 75 | 12,000 |

An additional 714 warm-up requests were executed.

Concurrent experiments use 1, 2, 4, 8, and 16 clients with independent HTTP sessions and closed-loop request execution.

Measurements include:

- Mean, median, P95, and P99 HTTP latency.
- Successful requests per second.
- HTTP and response-validation failures.
- Ordered asset-ID ranking stability.
- Normalized server CPU utilization.
- CPU time per request.
- Sampled resident set size (RSS).
- Concurrent throughput speedup and scaling efficiency.

## 4. Cold-Start Performance

Three independent process-cold trials were conducted for each CPU thread configuration.

| Metric | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|
| Server startup (s) | 3.967 | 3.774 | 3.775 |
| First text request (s) | 6.362 | 6.220 | 6.105 |
| Warm text latency (ms) | 19.38 | 17.76 | 18.93 |
| Loaded RSS (MiB) | 598.32 | 598.96 | 598.95 |

All nine trials completed successfully.

Lazy CLIP initialization introduces approximately six seconds of first-request latency. Once initialized, text-based recommendation operates at substantially lower latency.

The initial server RSS is approximately 274 MiB, increasing to approximately 599 MiB after CLIP initialization.

On Windows, the actual server process is identified through listening-port ownership rather than assuming that the launcher PID corresponds to the Uvicorn process.

## 5. Sequential HTTP Performance

Mean latency in milliseconds:

| Scenario | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|
| Indexed image | 9.94 | 5.74 | 6.51 |
| Text only | 22.82 | 20.65 | 21.53 |
| Hybrid | 26.74 | 23.30 | 21.10 |
| Hybrid filtered | 22.31 | 22.49 | 22.06 |
| Retrieval-weighted baseline | 20.59 | 21.50 | 23.15 |
| Confidence-weighted context | 20.54 | 19.58 | 21.61 |
| Missing predictions | 20.35 | 19.47 | 22.46 |
| Empty filter | 3.06 | 2.37 | 2.61 |
| Statistics | 2.91 | 2.84 | 2.67 |
| Configuration | 4.49 | 4.39 | 4.96 |

All predefined mean-latency targets were satisfied using the four-thread configuration.

The retrieval-weighted baseline uses retrieval-only ranking weights but retains the existing metadata retrieval pipeline. It should not be interpreted as a pure vector-search baseline.

## 6. Concurrent Performance

Maximum observed successful throughput:

| Workload | Threads | Clients | Requests/s |
|---|---:|---:|---:|
| Indexed image | 8 | 4 | 256.76 |
| Text only | 4 | 2 | 52.62 |
| Hybrid | 2 | 2 | 49.00 |

### Hybrid Throughput

| Concurrent clients | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|
| 1 | 43.91 | 44.47 | 39.93 |
| 2 | 49.00 | 41.26 | 41.81 |
| 4 | 41.43 | 36.47 | 40.01 |
| 8 | 34.89 | 34.72 | 35.21 |
| 16 | 35.55 | 37.27 | 34.83 |

Increasing concurrency does not necessarily increase throughput. Text and hybrid workloads exhibit increasing latency and limited throughput scaling at higher concurrency levels.

Potential contributing factors include CPU contention, serialized model inference, shared vector-store access, and request-processing overhead. Their individual effects require further profiling.

## 7. Computational Efficiency

Sequential hybrid recommendation:

| Metric | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|
| Mean latency (ms) | 26.74 | 23.30 | 21.10 |
| P95 latency (ms) | 36.40 | 39.62 | 27.35 |
| P99 latency (ms) | 56.44 | 58.30 | 29.97 |
| Normalized CPU utilization (%) | 22.38 | 44.77 | 89.31 |
| CPU time/request (ms) | 48.12 | 83.91 | 151.72 |

Increasing the thread count from two to eight reduces mean hybrid latency by approximately 21.1%, while increasing CPU time per request by approximately 3.15 times.

This demonstrates a latency–resource trade-off rather than a universal efficiency improvement.

## 8. Memory Consumption

| Threads | Maximum sampled server RSS (MiB) |
|---|---:|
| 2 | 613.11 |
| 4 | 619.96 |
| 8 | 637.44 |

The maximum sampled server RSS remained below 640 MiB across all evaluated configurations.

These measurements exclude the PostgreSQL process and benchmark client and do not represent exact instantaneous peak memory.

## 9. Reliability and Ranking Consistency

The main benchmark achieved:

- 12,000 successful measured HTTP requests.
- Zero HTTP or response-validation failures.
- 100% ordered asset-ID ranking stability within evaluated recommendation configurations.
- Consistent concurrent reference rankings.
- Unchanged database and vector-store resource counts.
- Successful resource monitoring across all configurations.

These results demonstrate operational consistency under the evaluated workload, rather than guaranteed production availability.

## 10. Recommended Runtime Profiles

| Profile | Threads | Intended use |
|---|---:|---|
| Resource-efficient | 2 | CPU-constrained environments |
| Balanced | 4 | General-purpose online recommendation |
| Latency-oriented | 8 | Selected latency-sensitive workloads |

Four intra-op threads are recommended as an initial balanced configuration.

Two threads provide a useful alternative when CPU cost and concurrent hybrid throughput are priorities.

These profiles are configuration recommendations, not automatically selected runtime policies.

## 11. Reproducibility

Start the benchmark server:

```powershell
python -m benchmarks.run_benchmark_server --threads 4 --interop-threads 4 --port 8000
```

Identify the actual listening server process:

```powershell
$serverPid = Get-NetTCPConnection -LocalPort 8000 -State Listen |
    Select-Object -First 1 -ExpandProperty OwningProcess
```

Run the sequential benchmark:

```powershell
python -m benchmarks.benchmark_recommendation_api `
    --mode sequential `
    --scenarios all `
    --warmup 10 `
    --repeats 100 `
    --server-pid $serverPid `
    --server-threads 4 `
    --server-interop-threads 4 `
    --sampling-interval 0.1 `
    --output outputs/recommendation_api_sequential_threads_4.json
```

Run the concurrent benchmark:

```powershell
python -m benchmarks.benchmark_recommendation_api `
    --mode concurrent `
    --scenarios image_only text_only hybrid `
    --clients 1 2 4 8 16 `
    --warmup 3 `
    --repeats 200 `
    --server-pid $serverPid `
    --server-threads 4 `
    --server-interop-threads 4 `
    --sampling-interval 0.1 `
    --output outputs/recommendation_api_concurrent_threads_4.json
```

Repeat using two and eight threads with distinct output filenames.

With the server stopped, execute the cold-start benchmark:

```powershell
python -m benchmarks.benchmark_cold_start
```

Existing JSON reports are protected against accidental overwriting.

## 12. Limitations

- The evaluation uses a small collection of 20 indexed assets and fixed query inputs.
- Results do not establish scalability to large production collections.
- Concurrent clients follow a closed-loop workload rather than an externally controlled arrival process.
- The evaluation uses a single Uvicorn worker and Qdrant local mode.
- CPU and memory measurements focus on the API server process.
- Cold-start experiments use locally cached model files.
- Periodic RSS measurements do not capture exact instantaneous memory peaks.
- Main benchmark configurations are not independently repeated across multiple experimental sessions.
- Thread counts are configured by the server launcher and recorded in benchmark reports; they are not independently revalidated during every request.
- Ranking stability measures ordered asset identifiers, not human relevance or recommendation quality.
- No direct energy-consumption measurements were performed.

## 13. Future Optimization

Potential optimization opportunities include:

- Optional CLIP warm-up during application startup.
- Query embedding caching.
- Workload-aware inference batching.
- Profiling model inference and shared-resource contention.
- Configurable concurrency limits and request backpressure.
- External Qdrant deployment.
- Larger-scale workload and dataset evaluation.
- Long-duration resource monitoring.

## 14. Conclusion

The context-aware recommendation API demonstrates low warm-request latency, consistent ranking behavior, and reliable execution across 75 evaluated configurations.

All 12,000 measured requests completed successfully, with maximum sampled server RSS below 640 MiB.

The results highlight the importance of balancing inference latency, CPU cost, and concurrency when deploying multimodal recommendation systems on resource-constrained hardware.