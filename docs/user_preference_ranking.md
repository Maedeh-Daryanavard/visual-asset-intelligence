# Explainable User Preference-Based Ranking

## Overview

The Visual Asset Intelligence platform extends context-aware multimodal recommendation with explicit user preferences over aesthetic attributes. Personalization uses existing aesthetic predictions without additional model training or online aesthetic inference.

## Architecture

The personalization pipeline integrates:

- DINOv2 and CLIP multimodal retrieval
- Qdrant vector search
- PostgreSQL aesthetic predictions and preference profiles
- Attribute normalization and preference matching
- Weighted personalized reranking
- Criterion-level and attribute-level explanations
- FastAPI endpoints and command-line interfaces

## Ranking Formulation

The personalized recommendation score is:

`R = wr × Sr + wa × Sa + wc × Sc + wp × Sp`

Where:

- Sr: normalized retrieval score
- Sa: overall aesthetic score
- Sc: scene compatibility
- Sp: user preference similarity

Preference similarity is calculated as the importance-weighted average of attribute-level target similarities:

`Sp = sum(pj × (1 − |aj − tj|)) / sum(pj)`

Here, aj represents the normalized predicted attribute, tj the user's target, and pj the attribute importance.

Effective ranking weights are normalized over active and available criteria according to the selected missing-prediction policy.

## Default Ranking Weights

| Criterion | Standard | Personalized |
|---|---:|---:|
| Retrieval | 0.60 | 0.45 |
| Aesthetic | 0.25 | 0.20 |
| Context | 0.15 | 0.15 |
| Preference | 0.00 | 0.20 |

## Supported Attributes

BalancingElements, ColorHarmony, Content, DoF, Light, MotionBlur, Object, Repetition, RuleOfThirds, Symmetry, and VividColor.

Nine attributes are normalized from their native signed ranges. Repetition and Symmetry retain their native unit ranges. Original predictions remain unchanged in PostgreSQL.

## Preference Profiles

Profiles support inline and persistent configurations. Each profile contains a name and a collection of unique aesthetic attributes with normalized targets and importance values.

Persistent profiles are stored in PostgreSQL using SQLAlchemy and Alembic-managed migrations.

## Missing Data Handling

Attribute-level policies:

- strict: require all positively weighted requested attributes.
- available_only: calculate similarity using available requested attributes.

Ranking-level policies:

- retrieval_only
- redistribute
- exclude

Missing data and effective ranking weights are exposed through recommendation explanations.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /profiles | Create profile |
| GET | /profiles | List profiles |
| GET | /profiles/{profile_id} | Retrieve profile |
| PUT | /profiles/{profile_id} | Replace profile |
| DELETE | /profiles/{profile_id} | Delete profile |
| POST | /recommendation/recommend | Generate recommendations |
| GET | /recommendation/config | Retrieve supported configuration |

## CLI Usage

Inline personalization:

`python -m scripts.recommend_images --query "A beautiful mountain landscape" --target-scene landscape --profile-json outputs/color_profile.json --explain`

Stored profile personalization:

`python -m scripts.recommend_images --query "A beautiful mountain landscape" --profile-id PROFILE_UUID --explain`

## Controlled Evaluation

Five text queries and three attribute groups were evaluated using opposing preference targets while keeping ranking weights fixed.

Evaluation weights were retrieval 0.45, aesthetic 0.20, context 0.00, and preference 0.35.

| Metric | Result |
|---|---:|
| Controlled experiments | 15 |
| Recommendation requests | 30 |
| Directionally consistent experiments | 15/15 |
| Changed Top-5 rankings | 14/15 |
| Mean normalized attribute difference | +0.1903 |
| Mean Top-5 overlap | 40% |

Mean attribute differences:

| Attribute group | Difference |
|---|---:|
| Color | +0.1477 |
| Content | +0.4150 |
| Composition | +0.0082 |

## Performance Benchmark

The benchmark evaluated three retrieval modalities, two ranking modes, and three CPU thread configurations.

- Measured requests: 1,800
- Warmup requests: 90
- CPU: Intel Core i7-1165G7
- Dataset: 20 indexed images
- Execution: warm, sequential, CPU-only engine inference

Four CPU threads achieved the lowest mean latency across all six workload scenarios.

| Modality | Standard mean | Personalized mean | Personalized P95 | Additional latency |
|---|---:|---:|---:|---:|
| Text | 15.06 ms | 18.31 ms | 21.06 ms | 3.25 ms |
| Indexed image | 3.31 ms | 6.15 ms | 8.04 ms | 2.84 ms |
| Hybrid | 16.28 ms | 20.40 ms | 22.38 ms | 4.12 ms |

Hybrid personalized reranking required approximately 1.14 ms on average. Peak sampled process RSS was approximately 583.6 MiB in the four-thread benchmark.

Most additional hybrid latency originated from loading attribute metadata rather than weighted scoring.

## Validation

Validation includes profile persistence, input validation, missing-data handling, contribution consistency, inline/stored ranking equivalence, legacy ranking compatibility, REST API integration, and CLI execution.

The targeted API and CLI regression suite passed 265 tests. Real HTTP validation passed all 25 reported profile and recommendation checks.

## Reproducibility

Run the controlled evaluation:

`python -m scripts.evaluate_preference_effect`

Run the benchmark:

`python -m benchmarks.benchmark_personalization --threads 4 --repeats 100 --warmup 5`

## Limitations

- Evaluation uses a small dataset and synthetic preference profiles.
- Preference consistency does not establish human satisfaction or semantic relevance improvements.
- Composition attributes exhibit limited sensitivity in the current dataset.
- Benchmark results exclude HTTP overhead, cold starts, and concurrent workloads.
- Occasional latency spikes were observed, including a maximum hybrid personalized latency of approximately 131 ms with four CPU threads.
- Stored-profile resolution overhead was not separately benchmarked.
- Authentication and profile ownership enforcement are not implemented.
- The system uses explicit preferences rather than learned user behavior or collaborative filtering.

## Future Work

- Evaluation on larger datasets with human preference annotations.
- Joint optimization of semantic relevance and personalization.
- Feedback-driven preference learning.
- Learning-to-rank approaches.
- Profile authentication and access control.
- Dashboard integration.