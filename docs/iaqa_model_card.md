# Model Card — Scene-Aware Image Aesthetic Quality Assessment

## 1. Model Overview

The Scene-Aware IAQA model predicts overall image aesthetic quality and eleven aesthetic attributes by integrating visual representations with semantic scene information.

The model was developed as part of doctoral research in Computer Science at the University of Groningen and subsequently integrated into the Visual Asset Intelligence platform.

## 2. Model Details

| Property | Description |
|---|---|
| Model name | Scene-Aware ViT |
| Task | Image Aesthetic Quality Assessment |
| Visual backbone | DINOv2 ViT-S/14 |
| Scene classifier | ResNet-18 |
| IAQA input resolution | 336 × 336 |
| Scene classifier input resolution | 160 × 160 |
| Scene categories | 10 |
| Aesthetic attributes | 11 |
| Inference framework | PyTorch |
| Deployment interface | FastAPI |
| Supported local inference device | CPU |

## 3. Architecture

The model integrates:

- Pretrained DINOv2 visual representations.
- Multi-level feature extraction.
- Scene embeddings and scene-conditioned feature processing.
- Multi-column prediction architecture.
- Scene-specific mixture-of-experts components.
- Adaptive fusion of prediction outputs.
- Multi-task aesthetic score and attribute prediction.
- Test-time augmentation and linear score calibration.

A separate ResNet-18 classifier predicts the semantic scene category used by the aesthetic assessment model.

## 4. Model Inputs

Supported image formats include JPEG, PNG, WebP, and BMP.

Images are validated, converted to RGB, and processed according to the preprocessing requirements of each model.

## 5. Model Outputs

The inference pipeline produces:

- Overall aesthetic score.
- Predicted scene category.
- Scene classification confidence.
- Eleven aesthetic attribute scores.
- Model version identifier.
- Inference latency.
- Prediction timestamp.

### Aesthetic Attributes

| Attribute | Native output range |
|---|---|
| BalancingElements | [-1, 1] |
| ColorHarmony | [-1, 1] |
| Content | [-1, 1] |
| DoF | [-1, 1] |
| Light | [-1, 1] |
| MotionBlur | [-1, 1] |
| Object | [-1, 1] |
| Repetition | [0, 1] |
| RuleOfThirds | [-1, 1] |
| Symmetry | [0, 1] |
| VividColor | [-1, 1] |

The overall aesthetic score is linearly calibrated and is not explicitly clipped to a fixed interval.

## 6. Training Data

The aesthetic assessment model was developed using the Aesthetics and Attributes Database (AADB), which contains images annotated with subjective aesthetic judgments and aesthetic attributes.

Semantic scene information is incorporated into the prediction architecture.

The original research dataset and trained model checkpoints are not distributed with this repository.

## 7. Original Research Evaluation

The following results were obtained during the original research evaluation on the unfiltered AADB test set.

| Metric | Research result |
|---|---:|
| Overall score SRCC | 0.7432 |
| Overall score PLCC | 0.7470 |
| Mean attribute SRCC | 0.468 |

These values describe the original research evaluation and should not be interpreted as independently reproduced performance measurements of the current application.

## 8. Deployment Evaluation

The application includes a CPU benchmarking pipeline to evaluate:

- Model loading time.
- Mean inference latency.
- Median inference latency.
- P95 inference latency.
- Inference throughput.
- Sampled process memory consumption.

Deployment measurements are documented separately in the benchmark report.

## 9. Intended Use

The model is intended for research and exploratory applications involving:

- Visual asset analysis.
- Image aesthetic assessment.
- Content-based recommendation.
- Context-aware visual retrieval.
- Image organization and ranking.
- Research on human aesthetic judgments.

## 10. Limitations

- Aesthetic judgments are subjective and culturally dependent.
- Predictions may reflect biases present in the training dataset.
- Performance may decrease on out-of-distribution images.
- Errors in scene classification may affect aesthetic predictions.
- Scene classification confidence is not necessarily a calibrated probability.
- Individual attribute predictions do not establish causal explanations.
- CPU inference performance depends on hardware and runtime configuration.
- The current model version identifier primarily represents the aesthetic model checkpoint and does not fully capture all pipeline components.

## 11. Responsible Use

The model should support human decision-making rather than replace human judgment.

Predictions should not be interpreted as objective or universal measures of beauty, nor used as the sole basis for high-impact decisions involving individuals.

## 12. Reproducibility and Testing

The application provides:

- Explicit preprocessing implementations.
- Checkpoint-based model initialization.
- Automated schema and preprocessing tests.
- Mock-based inference pipeline tests.
- REST API tests.
- PostgreSQL integration tests.
- CPU benchmarking scripts.
- Continuous integration workflows.

Reproducing the original research performance requires access to the corresponding checkpoints, dataset splits, evaluation procedures, and compatible software dependencies.

## 13. Model Availability

Research checkpoints are managed separately from the public application repository.

Access and redistribution are subject to applicable ownership, licensing, and institutional requirements.

## 14. Future Improvements

- Complete pipeline-level model versioning.
- Hybrid ANN–SNN inference integration.
- Accuracy–efficiency benchmarking.
- Model registry and experiment tracking.
- Explainable AI integration.
- Context-aware recommendation.
- Model monitoring and distribution-shift detection.

## Scene-Aware IAQA CPU Benchmark

### Benchmark Configuration

- Device: CPU (PyTorch CPU)
- Operating system: Windows
- Processor: 11th Gen Intel Core i7-1165G7 @ 2.80 GHz
- Physical cores: 4
- Logical processors: 8
- RAM: 16 GB
- Batch size: 1
- Warm-up iterations: 3
- Scene classifier: ResNet-18
- Aesthetic model: Scene-Aware DINOv2 ViT-S/14
- Test-time augmentation: Enabled

**Software Versions**

| Package | Version |
|---|---|
| Python | 3.12.2 |
| PyTorch | 2.15.0+cpu |
| Torchvision | 0.29.2+cpu |
| Timm | 1.0.31 |
| Albumentations | 1.4.24 |

### Thread Configuration Comparison

| Threads | Images | Mean (ms) | P95 (ms) | Images/s | Sampled RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| 2 | 20 | 425.75 | 459.41 | 2.35 | 737.05 |
| 4 | 20 | 424.77 | 523.04 | 2.35 | 738.02 |
| 8 | 20 | 313.50 | 410.81 | 3.19 | 738.76 |

### Benchmark Scope

The measured latency includes image loading, validation, hashing, scene classification, aesthetic inference, test-time augmentation, and prediction schema construction.

Memory measurements represent sampled process RSS rather than exact peak memory consumption.

### Benchmark Observations

- 8 threads achieved the best performance, with a mean latency of 313.50 ms per image.
- Compared with 2 threads, 8 threads reduced mean latency by approximately 26.4%.
- Throughput increased from 2.35 to 3.19 images/s.
- Sampled memory usage remained relatively stable across all thread configurations, at approximately 737–739 MiB.
- Increasing the thread count from 2 to 4 did not provide a meaningful throughput improvement.

These results are based on 20 images per configuration and should be considered an initial CPU benchmark rather than a comprehensive performance evaluation.

### Reproduce Benchmark

```powershell
python benchmarks/benchmark_iaqa.py --num-images 20 --threads 2

python benchmarks/benchmark_iaqa.py --num-images 20 --threads 4

python benchmarks/benchmark_iaqa.py --num-images 20 --threads 8