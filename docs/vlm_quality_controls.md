# VLM quality controls and validation-split comparison

## Observed limitation

The initial SmolVLM-256M structured-output pilot completed all ten images.
Nine scene outputs were parseable; every one was architecture. Exact
agreement with the reference was 1/10. Three object responses passed
format checks, including "the street is busy" and "the sun is shining
brightly", which are not object names. A passing run and a passing schema
are not evidence of factual accuracy.

The 256M model remains a viable **candidate caption generator** given the
previous CPU timing and memory results. Caption ground truth requires
human inspection. A dedicated scene classifier already exists in the
project; generated VLM scene labels must not replace its predictions or
reference annotations. Object phrases and scene labels remain experimental.

## Revised comparison

- Candidates: SmolVLM-256M-Instruct and SmolVLM-500M-Instruct.
- The second model uses the same Idefics3 adapter, with an explicit pinned
  checkpoint revision and safe tensor weights.
- Compare on the same balanced, CADB-matched **validation** sample.
- Use one fixed prompt set (v2), same image resizing, temperature, token
  budgets, CPU device and thread count for both candidates.
- Compare exact reference agreement, parse coverage, manual caption/object
  review, request latency and sampled process RSS.
- Schema 1.1 rejects common copula/finite-verb sentences in object fields.
  This is a conservative lexical screen, not proof of noun-phrase validity.
  The original schema 1.0 parser remains available for reading prior reports.
- Exclude any exact asset hash in the held-out test manifest when preparing
  the validation sample. The initial ten test images have already been
  inspected; future results on them are exploratory, not blind evidence.

The 500M checkpoint has approximately 1.02 GB of Safetensors weights
([model repository](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/tree/8ae59b6888673d92707f5ed71b7496753cc13935)).
Float32 CPU inference consumes more memory than the downloaded weight file.
The CLI checks available RAM before loading (3.5 GiB for 256M, 4.5 GiB
for 500M); these thresholds are not guarantees. Run one model per separate
process and explicitly opt in to a download only for the new snapshot.

## Commands

```powershell
python -m scripts.prepare_dataset --split validation --require-scene --output data/manifests/validation_vlm_candidates.json

python -m scripts.extract_visual_metadata --manifest data/manifests/validation_vlm_candidates.json --heldout-manifest data/manifests/test_content_safe_872.json --model 256m --per-scene 1 --seed 42 --threads 4 --output outputs/evaluation/vlm/val_256m.json

python -m scripts.extract_visual_metadata --manifest data/manifests/validation_vlm_candidates.json --heldout-manifest data/manifests/test_content_safe_872.json --model 500m --per-scene 1 --seed 42 --threads 4 --allow-download --output outputs/evaluation/vlm/val_500m.json
```

Open the respective HTML review reports. Do not judge caption correctness
from fluency alone. Scene agreement on ten samples is an exploratory
signal, not a model-wide accuracy estimate. If the larger model is not
meaningfully more useful for caption/metadata quality, keep the smaller
model. Regardless of model selection, retain specialized scene predictions
as a separate source and never automatically treat generated observations
as verified facts.

No database writes or generation API endpoint are introduced here.
