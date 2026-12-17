# Evidence-bound visual metadata extraction

## Validated starting point

The local SmolVLM-256M-Instruct CPU pilot used the pinned checkpoint,
float32 and four threads at a 512-pixel processor longest edge. Five captions
were produced in both the first and cached runs. In the cached run:

| Measurement | Result |
|---|---:|
| Cold adapter request | 5.289 s |
| Mean of four warm requests | 2.173 s |
| Sampled peak process RSS | 1,767.9 MiB |
| Total script duration | 17.169 s |

These are measurements from one machine and five images, not throughput or
accuracy guarantees. The sample was not scene-balanced. Caption factual
accuracy requires comparison to the actual photographs.

## Exploratory structured-output finding (v1)

The first ten-scene test pilot completed all requests but returned the label
architecture for all nine parseable scene responses. Exact reference
agreement was 1/10; object format was accepted for three images, including
two sentence-like false accepts. This establishes a limitation of that
prompt/model combination on this small sample, not a population-wide
accuracy estimate. The original JSON and parser remain available for
reproducibility. Do not treat these predictions as reliable retrieval facts.

See [VLM quality controls](vlm_quality_controls.md) for the new validation
experiment and the distinction between generated and specialized predictions.

## Structured extraction (v2)

For each verified image the service issues three independently bounded,
greedy prompts: caption (64 output tokens), scene label (16 tokens), and
objects (48 tokens). The application assembles the JSON; the small VLM is
not required to generate JSON itself. All three raw generation responses,
token counts, timings, provider identity, model revision, prompt version
and content-hash asset identity are retained in the validated record.

Scene labels are accepted only from the existing 10-category vocabulary,
with an optional exact "scene:" prefix or trailing period. Unknown or
unrecognized answers yield a null label and explicit field status.
Object terms use a conservative comma-separated format with a maximum of
five short terms. Schema 1.1 screens out obvious finite-verb sentences. They are deduplicated and their raw response is preserved.
Unknown or unsupported formats yield an empty list and an explicit status.
Accepted means the output matches the required format, not that the
model's content is verified or guaranteed to be a noun phrase.

The schema checks that the derived fields exactly reproduce the raw
responses under the parsers, and rejects inconsistent evidence or mock
provenance. No human annotation, specialized IAQA score or scene classifier
result is supplied as a generation prompt.

## Run the scene-balanced pilot

The CLI chooses one CADB-matched reference per scene, reproducibly,
using seed 42. A missing class fails with a clear error; do not silently
substitute other scenes or classifier-filled labels.

```powershell
python -m scripts.extract_visual_metadata --manifest data/manifests/test_content_safe_872.json --per-scene 1 --seed 42 --threads 4 --output outputs/evaluation/vlm/metadata_pilot_10.json
```

The pinned snapshot must already be cached unless the command is explicitly
run with --allow-download. No network resolution is requested by the
application default registry. The command creates a
JSON report and a self-contained HTML contact sheet next to it.
Open the HTML locally to inspect every image with the caption,
generated scene and objects. Raw scene and object responses are included.
Outputs are local evaluation artifacts; do not commit image thumbnails,
data manifests or model weights.

The report summarizes accepted scene/object formats and exact VLM-to-CADB
scene agreement for this small pilot. Reference labels are used for sampling
and analysis only, and are not part of generated metadata. Exact scene
agreement on ten selected examples is exploratory; it cannot establish
overall classifier performance or hallucination rates.

## Integration and limitations

The application's default registry now includes the local SmolVLM adapter.
Generation remains disabled unless explicitly selected. Status inspection
does not load weights; real inference loads only the pinned local snapshot.
No generation HTTP endpoint, database migration or metadata persistence
is introduced at this stage. The following stage will persist validated
predictions independently of IAQA scores and reference annotations.

The `torch_dtype` deprecation warning seen on Transformers 4.57 is nonfatal;
the keyword is retained for compatibility with the project's lower supported
Transformers versions. Runtime errors and soft timeouts must still be handled
by callers.

## Unit validation

```powershell
python -m pytest tests/test_visual_metadata.py tests/test_smolvlm_provider.py -q
```

All test doubles are offline. Real caption correctness is not asserted by
these tests.
