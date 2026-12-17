"""Generate bounded semantic observations and retain each raw model response."""

import hashlib
import random
from collections import defaultdict

from visual_asset_intelligence.datasets.aadb import SCENE_LABELS
from visual_asset_intelligence.generation.errors import GenerationConfigError
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.generation.smolvlm import (
    MODEL_REVISIONS,
    PROVIDER_NAME,
    get_model_revision,
)
from visual_asset_intelligence.schemas.generation import (
    GenerationOptions,
    VisionGenerationRequest,
)
from visual_asset_intelligence.schemas.visual_metadata import (
    VisualMetadata,
    parse_objects,
    parse_scene,
)

CAPTION_PROMPT = (
    "Describe the visible contents of this photograph in one concise sentence. "
    "Mention the main subject and setting. Do not invent details."
)
# Fixed before the fresh validation-split comparison.
SCENE_PROMPT = (
    "Scene type? Choose one: animal, architecture, cityscape, human, indoor, "
    "landscape, night, other, plant, static, unknown. Answer with one word."
)
OBJECTS_PROMPT = (
    "What objects are visible? List up to five object names, separated by commas. "
    "Answer unknown if unsure."
)
PROMPT_VERSION = "smolvlm-metadata-v2"
PROMPTS = {
    "caption": CAPTION_PROMPT,
    "scene": SCENE_PROMPT,
    "objects": OBJECTS_PROMPT,
}


def select_scene_samples(manifest: dict, per_scene: int, seed: int):
    """Select equally sized groups from known CADB-matched scene references."""
    if not 1 <= per_scene <= 5:
        raise ValueError("per_scene must be within 1-5.")
    groups = defaultdict(list)
    for sample in manifest["samples"]:
        label = sample.get("reference_scene_label")
        if label in SCENE_LABELS and sample.get("scene_label_source") == "cadb_match":
            groups[label].append(sample)

    randomizer = random.Random(seed)
    selected = []
    for label in SCENE_LABELS:
        candidates = sorted(groups[label], key=lambda sample: sample["asset_id"])
        if len(candidates) < per_scene:
            raise ValueError(f"Not enough CADB-matched images for scene: {label}")
        selected.extend(randomizer.sample(candidates, per_scene))
    return selected


def extract_metadata(service: GenerationService, image: ImageInput) -> VisualMetadata:
    """Issue three deterministic prompts, never passing reference annotations."""
    status = service.configuration().vision
    if (
        status.provider != PROVIDER_NAME
        or status.model not in MODEL_REVISIONS
        or status.kind != "local"
        or status.status != "registered"
    ):
        raise GenerationConfigError("Metadata extraction requires local SmolVLM.")

    def generate(prompt, budget):
        request = VisionGenerationRequest(
            prompt=prompt,
            options=GenerationOptions(max_output_tokens=budget, temperature=0),
        )
        return service.generate_vision(request, image)

    caption = generate(CAPTION_PROMPT, 64)
    scene = generate(SCENE_PROMPT, 16)
    objects = generate(OBJECTS_PROMPT, 48)
    scene_label, scene_status = parse_scene(scene.text)
    object_terms, objects_status = parse_objects(objects.text)
    return VisualMetadata(
        asset_id=hashlib.sha256(image.data).hexdigest(),
        model_revision=get_model_revision(status.model),
        prompt_version=PROMPT_VERSION,
        caption=caption.text.strip(),
        scene_label=scene_label,
        scene_status=scene_status,
        objects=object_terms,
        objects_status=objects_status,
        caption_response=caption,
        scene_response=scene,
        objects_response=objects,
    )
