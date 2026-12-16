# Dataset Management and Reproducibility

## Overview

The platform provides a reusable dataset management pipeline for reproducible visual retrieval, aesthetic assessment, and recommendation experiments.

Images are stored centrally and selected through versioned JSON manifests, eliminating unnecessary dataset duplication.

## Dataset Structure

```text
data/
├── raw/
│   └── images/
├── annotations/
├── manifests/
└── queries/
```

Raw images, annotations, and generated manifests are excluded from Git version control.

## Dataset Integrity

The AADB dataset was audited using image decoding, annotation validation, filename matching, and SHA-256 content fingerprinting.

| Metric | Result |
|---|---:|
| Physical images | 9,958 |
| Valid images | 9,958 |
| Corrupted images | 0 |
| Unique content hashes | 9,931 |
| Duplicate content groups | 27 |
| Validation/test filename overlaps | 127 |
| Train/test content overlaps | 1 |
| Train/validation content overlaps | 1 |
| Final evaluation images | 872 |

The evaluation subset excludes test images sharing filenames or exact binary content with training or validation images.

## Scene Label Provenance

Scene annotations distinguish between CADB-matched reference labels, classifier-generated labels, and missing labels.

The final evaluation subset contains 834 CADB-matched scene labels and 38 missing scene labels.

Missing reference labels are preserved rather than replaced with model predictions during evaluation.

## Reproducible Dataset Selection

The dataset management module supports:

- Train, validation, and test split selection.
- Deterministic random sampling.
- Scene-stratified sampling.
- Scene-specific filtering.
- Missing-scene filtering.
- Exact-content overlap exclusion.
- Image and annotation fingerprinting.
- Manifest integrity verification.

## Usage

### Audit dataset annotations

```bash
python -m scripts.audit_dataset
```

### Audit image integrity

```bash
python -m scripts.audit_image_integrity
```

### Generate a stratified pilot dataset

```bash
python -m scripts.prepare_dataset --split test --limit 100 --seed 42 --sampling stratified --integrity-report outputs/image_integrity_audit.json --output data/manifests/test_stratified_100.json
```

### Generate the complete evaluation dataset

```bash
python -m scripts.prepare_dataset --split test --integrity-report outputs/image_integrity_audit.json --output data/manifests/test_content_safe_872.json
```

### Verify a manifest

```bash
python -m scripts.verify_dataset_manifest --manifest data/manifests/test_content_safe_872.json
```

## Evaluation Subsets

| Subset | Images | Purpose |
|---|---:|---|
| Stratified pilot | 100 | Pipeline validation |
| Content-safe test | 872 | Comprehensive evaluation |
| Scene-labelled test | 834 | Scene-aware evaluation |

## Automated Testing

```bash
python -m pytest tests/test_dataset_selection.py tests/test_dataset_manifest.py -v
```

All 45 dataset management tests passed during local validation.

Tests use synthetic fixtures and do not require access to the original AADB dataset.

## Limitations

- SHA-256 detects exact binary duplicates, not all perceptually similar images.
- CADB-matched labels are treated as reference annotations rather than infallible ground truth.
- Stratified sampling approximately preserves the original scene distribution and does not guarantee class balance.
- The integrity audit must be regenerated whenever source images or split annotations change. Selected-image fingerprint verification alone cannot detect all changes outside the selected subset.
- Dataset integrity does not independently establish the absence of leakage during historical model training.
- Dataset files and pretrained research checkpoints are not distributed with the repository.