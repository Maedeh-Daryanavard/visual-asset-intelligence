# Local SmolVLM CPU pilot

This is the first real vision-language adapter experiment in Phase 3.
It does not replace the specialized scene-aware IAQA model and does not
write generated metadata to the application or evaluation database.

## Model and resource policy

- Model: [HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)
- Pinned revision: `2dc2b1f7d13f6ba939bdb21811852ffb5f066727`
- The model card documents image-conditioned text generation and Apache-2.0 licensing.
- The model repository lists a roughly 513 MB Safetensors weight file; actual
  process RAM on CPU is higher and must be measured.
- Runtime: PyTorch CPU, float32, eager attention, image processor capped to
  a 512-pixel longest edge, one image at a time, greedy decoding.
- No CUDA, cloud generation, new model SDK, ONNX downloads or Docker required.
- The existing optional vision extra supplies PyTorch, Transformers and psutil;
  Hugging Face Hub is a Transformers dependency.
- The first run explicitly authorizes downloading only the pinned checkpoint
  and tokenizer/configuration files. Subsequent runs use the local cache.
- No repository-provided remote Python code is executed; weights use Safetensors.
- 3.5 GiB available RAM is a conservative preflight threshold, not a guarantee
  against memory exhaustion. Close other model processes during the pilot.

## Pilot workflow

The adapter implements the Phase 3 vision provider interface. The pilot CLI
registers it in its own local registry, without enabling it in the application
default registry. GenerationService provides lazy initialization, one request
at a time, and response provenance. No public generation endpoint is exposed.

Use the existing test pilot manifest, e.g.:

```powershell
python -m scripts.pilot_smolvlm --manifest data/manifests/test_stratified_100.json --limit 5 --seed 42 --threads 4 --allow-download --output outputs/evaluation/vlm/pilot_5.json
```

The same command without `--allow-download` checks cached offline execution.
The model is loaded once per command, not once per image. The first request
includes model initialization; the remaining requests are warm for that instance.
Snapshot resolution is timed separately. The report preserves the manifest
fingerprint, asset IDs, fixed prompt, checkpoint revision, package versions,
captions, token counts, per-request times and sampled peak process RSS.

The report status indicates pipeline completion, not caption correctness.
Inspect the sampled images and captions for subject/scene accuracy,
hallucinations and repetition before moving to automated semantic metadata.
No ground-truth scene label or aesthetic attribute is included in the prompt.
The timeout is cooperative (generation checks max_time between decoding
steps); it cannot forcibly interrupt native loading or preprocessing.
RSS is sampled every 100 ms and is not a guaranteed exact peak.

Tests use doubles without loading PyTorch or any model:

```powershell
python -m pytest tests/test_smolvlm_provider.py -q
```

The following stage integrates the adapter with the default registry and
introduces a separate metadata schema and validation workflow after the
CPU pilot has been inspected.
