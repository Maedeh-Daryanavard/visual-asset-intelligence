"""Pinned, CPU-first text generation with no implicit model downloads."""

from pathlib import Path
from time import perf_counter

from visual_asset_intelligence.generation.config import ModelConfig
from visual_asset_intelligence.generation.errors import (
    GenerationConfigError,
    GenerationLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from visual_asset_intelligence.generation.providers import TextProvider
from visual_asset_intelligence.schemas.generation import (
    ProviderOutput,
    TextGenerationRequest,
    TokenUsage,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "c89bee90d9f811437d9735454613c35b4a3c4dc8"
PROVIDER_NAME = "qwen"
MAX_INPUT_TOKENS = 2048
MIN_AVAILABLE_GIB = 4.0
MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
)
JSON_INSTRUCTION = (
    "Return exactly one valid JSON object, with double-quoted keys and strings. "
    "Do not include Markdown, code fences, explanations, or extra text."
)


def _check_model(model_id):
    if model_id != MODEL_ID:
        raise GenerationConfigError("Unsupported Qwen model identifier.")


def resolve_snapshot(*, model_id=MODEL_ID, allow_download=False) -> Path:
    """Resolve only a pinned text checkpoint; exclude ONNX and other weights."""
    _check_model(model_id)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ProviderUnavailableError("Install the vision dependencies.") from exc

    snapshot = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_files_only=not allow_download,
            allow_patterns=list(MODEL_FILES),
            max_workers=1,
        )
    )
    if snapshot.name != MODEL_REVISION:
        raise GenerationConfigError("Unexpected Qwen checkpoint revision.")
    if not all((snapshot / name).is_file() for name in MODEL_FILES):
        raise ProviderUnavailableError("The pinned Qwen snapshot is incomplete.")
    return snapshot


def _load_runtime(snapshot):
    try:
        import psutil
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ProviderUnavailableError("Install the vision dependencies.") from exc

    if psutil.virtual_memory().available / 1024**3 < MIN_AVAILABLE_GIB:
        raise ProviderUnavailableError("Insufficient available RAM for local Qwen.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    )
    model.to("cpu")
    model.eval()
    return torch, tokenizer, model


def _messages(request):
    messages = [message.model_dump() for message in request.messages]
    if request.options.output_format == "json":
        if messages[0]["role"] == "system":
            messages[0]["content"] += "\n" + JSON_INSTRUCTION
        else:
            messages.insert(0, {"role": "system", "content": JSON_INSTRUCTION})
    return messages


class QwenTextProvider(TextProvider):
    """Text adapter; the service validates the JSON object before returning it."""

    def __init__(self, config: ModelConfig, snapshot: Path):
        _check_model(config.model)
        if snapshot.name != MODEL_REVISION:
            raise GenerationConfigError("Unexpected Qwen checkpoint revision.")
        self._torch, self._tokenizer, self._model = _load_runtime(snapshot)
        self._max_output_tokens = config.max_output_tokens

    def generate(
        self, request: TextGenerationRequest, *, timeout_seconds: float
    ) -> ProviderOutput:
        start = perf_counter()
        if self._model is None:
            raise ProviderUnavailableError("Qwen adapter has been closed.")
        if request.options.max_output_tokens > self._max_output_tokens:
            raise GenerationLimitError("Requested output exceeds the token limit.")

        prompt = self._tokenizer.apply_chat_template(
            _messages(request), tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        input_count = int(inputs["input_ids"].shape[-1])
        if input_count > MAX_INPUT_TOKENS:
            raise GenerationLimitError("Qwen input exceeds the token limit.")

        remaining = timeout_seconds - (perf_counter() - start)
        if remaining <= 0:
            raise ProviderTimeoutError("Qwen preprocessing exceeded the timeout.")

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
            raise ProviderTimeoutError("Qwen generation exceeded the timeout.")

        new_tokens = output[0, input_count:]
        output_count = int(new_tokens.shape[-1])
        if output_count > request.options.max_output_tokens:
            raise GenerationLimitError("Qwen output exceeds the token limit.")
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return ProviderOutput(
            text=text,
            usage=TokenUsage(input_tokens=input_count, output_tokens=output_count),
        )

    def close(self):
        self._model = None
        self._tokenizer = None
        self._torch = None
