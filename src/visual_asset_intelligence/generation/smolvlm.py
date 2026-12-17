"""CPU-first SmolVLM adapter for an explicitly selected local model snapshot."""

from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps

from visual_asset_intelligence.generation.config import ModelConfig
from visual_asset_intelligence.generation.errors import (
    GenerationConfigError,
    GenerationLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.generation.providers import VisionProvider
from visual_asset_intelligence.schemas.generation import (
    ProviderOutput,
    TokenUsage,
    VisionGenerationRequest,
)

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
MODEL_REVISION = "2dc2b1f7d13f6ba939bdb21811852ffb5f066727"
MODEL_500_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
MODEL_500_REVISION = "8ae59b6888673d92707f5ed71b7496753cc13935"
MODEL_REVISIONS = {
    MODEL_ID: MODEL_REVISION,
    MODEL_500_ID: MODEL_500_REVISION,
}
PROVIDER_NAME = "smolvlm"
IMAGE_EDGE = 512
MAX_INPUT_TOKENS = 2048

# Do not download the alternative ONNX checkpoints in the repository.
MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.json",
    "chat_template.jinja",
    "model.safetensors",
)


def get_model_revision(model_id: str) -> str:
    try:
        return MODEL_REVISIONS[model_id]
    except KeyError as exc:
        raise GenerationConfigError("Unsupported SmolVLM model identifier.") from exc


def resolve_snapshot(*, model_id: str = MODEL_ID, allow_download: bool = False) -> Path:
    """Resolve only the pinned snapshot, opt in explicitly to downloading."""
    revision = get_model_revision(model_id)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ProviderUnavailableError(
            "Install the project's vision dependencies to use SmolVLM."
        ) from exc

    snapshot = snapshot_download(
        repo_id=model_id,
        revision=revision,
        allow_patterns=list(MODEL_FILES),
        local_files_only=not allow_download,
        max_workers=1,
    )
    path = Path(snapshot)
    if path.name != revision:
        raise GenerationConfigError("Unexpected model snapshot revision.")
    if not (path / "model.safetensors").is_file():
        raise ProviderUnavailableError("The pinned model weights are missing.")
    return path


def _load_runtime(snapshot: Path):
    # Optional imports stay inside the adapter loading path.
    try:
        import torch
        from transformers import AutoProcessor, Idefics3ForConditionalGeneration
    except ImportError as exc:
        raise ProviderUnavailableError(
            "SmolVLM requires the optional vision dependencies."
        ) from exc

    processor = AutoProcessor.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False, use_fast=False
    )
    # The checkpoint defaults to resizing to 2048px. Restrict its processor
    # itself, not just the input PIL image, to avoid expensive image tiling.
    processor.image_processor.size = {"longest_edge": IMAGE_EDGE}
    model = Idefics3ForConditionalGeneration.from_pretrained(
        str(snapshot),
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    )
    model.to("cpu")
    model.eval()
    return torch, processor, model


def prepare_image(image: ImageInput) -> Image.Image:
    """Decode orientation-corrected RGB pixels; bound the dimensions."""
    with Image.open(BytesIO(image.data)) as source:
        result = ImageOps.exif_transpose(source).convert("RGB")
    result.thumbnail((IMAGE_EDGE, IMAGE_EDGE), Image.Resampling.LANCZOS)
    return result


class SmolVLMProvider(VisionProvider):
    """Generate captions locally; load one verified checkpoint lazily via service."""

    def __init__(self, config: ModelConfig, snapshot: Path):
        revision = get_model_revision(config.model)
        if snapshot.name != revision:
            raise GenerationConfigError("Unexpected model snapshot revision.")
        self._torch, self._processor, self._model = _load_runtime(snapshot)

    def generate(
        self,
        request: VisionGenerationRequest,
        image: ImageInput,
        *,
        timeout_seconds: float,
    ) -> ProviderOutput:
        start = perf_counter()
        if self._model is None:
            raise ProviderUnavailableError("SmolVLM adapter has been closed.")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": request.prompt},
                ],
            }
        ]
        prompt = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        with prepare_image(image) as pixels:
            inputs = self._processor(text=prompt, images=[pixels], return_tensors="pt")
        input_count = int(inputs["input_ids"].shape[-1])
        if input_count > MAX_INPUT_TOKENS:
            raise GenerationLimitError("SmolVLM input exceeds the token limit.")

        remaining = timeout_seconds - (perf_counter() - start)
        if remaining <= 0:
            raise ProviderTimeoutError("SmolVLM preprocessing exceeded the timeout.")

        options = {
            "max_new_tokens": request.options.max_output_tokens,
            "do_sample": request.options.temperature > 0,
            "max_time": remaining,
        }
        if request.options.temperature > 0:
            options["temperature"] = request.options.temperature

        with self._torch.inference_mode():
            output = self._model.generate(**inputs, **options)
        if perf_counter() - start > timeout_seconds:
            raise ProviderTimeoutError("SmolVLM generation exceeded the timeout.")

        # Decoder-only generation includes the prompt. Decode generated tokens only.
        new_tokens = output[0, input_count:]
        output_count = int(new_tokens.shape[-1])
        text = self._processor.decode(new_tokens, skip_special_tokens=True).strip()
        return ProviderOutput(
            text=text,
            usage=TokenUsage(input_tokens=input_count, output_tokens=output_count),
        )

    def close(self) -> None:
        self._model = None
        self._processor = None
        self._torch = None
