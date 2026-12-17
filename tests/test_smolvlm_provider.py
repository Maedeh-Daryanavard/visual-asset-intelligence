"""SmolVLM adapter tests using injected doubles, never model downloads."""

import sys
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from visual_asset_intelligence.generation.config import ModelConfig
from visual_asset_intelligence.generation.errors import (
    GenerationConfigError,
    GenerationLimitError,
    ProviderUnavailableError,
)
from visual_asset_intelligence.generation.image_input import ImageInput
from visual_asset_intelligence.generation.smolvlm import (
    MODEL_FILES,
    MODEL_ID,
    MODEL_REVISION,
    PROVIDER_NAME,
    SmolVLMProvider,
    prepare_image,
    resolve_snapshot,
)
from visual_asset_intelligence.schemas.generation import (
    GenerationOptions,
    VisionGenerationRequest,
)


def make_image():
    buffer = BytesIO()
    Image.new("RGBA", (1024, 512)).save(buffer, format="PNG")
    return ImageInput(buffer.getvalue())


class SmolVLMTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(provider=PROVIDER_NAME, model=MODEL_ID)
        self.snapshot = Path("cache") / MODEL_REVISION
        self.torch = MagicMock()
        self.processor = MagicMock()
        self.model = MagicMock()
        self.processor.apply_chat_template.return_value = "prompt"
        self.processor.return_value = {"input_ids": SimpleNamespace(shape=(1, 100))}
        self.generated = SimpleNamespace(shape=(6,))
        self.model.generate.return_value.__getitem__.return_value = self.generated
        self.processor.decode.return_value = " A photograph of a flower. "
        patcher = patch(
            "visual_asset_intelligence.generation.smolvlm._load_runtime",
            return_value=(self.torch, self.processor, self.model),
        )
        self.loader = patcher.start()
        self.addCleanup(patcher.stop)

    def test_downscale_and_rgb(self):
        with prepare_image(make_image()) as image:
            self.assertEqual(image.size, (512, 256))
            self.assertEqual(image.mode, "RGB")

    def test_generation_only_decodes_new_tokens(self):
        provider = SmolVLMProvider(self.config, self.snapshot)
        result = provider.generate(
            VisionGenerationRequest(
                prompt="Describe",
                options=GenerationOptions(max_output_tokens=16),
            ),
            make_image(),
            timeout_seconds=30,
        )
        self.assertEqual(result.text, "A photograph of a flower.")
        self.assertEqual(result.usage.input_tokens, 100)
        self.assertEqual(result.usage.output_tokens, 6)
        self.processor.decode.assert_called_once_with(
            self.generated, skip_special_tokens=True
        )
        self.model.generate.return_value.__getitem__.assert_called_once_with(
            (0, slice(100, None))
        )
        self.assertEqual(self.model.generate.call_args.kwargs["max_new_tokens"], 16)
        self.assertFalse(self.model.generate.call_args.kwargs["do_sample"])
        self.assertNotIn("temperature", self.model.generate.call_args.kwargs)
        self.loader.assert_called_once_with(self.snapshot)

    def test_sampling_temperature(self):
        provider = SmolVLMProvider(self.config, self.snapshot)
        provider.generate(
            VisionGenerationRequest(
                prompt="Describe",
                options=GenerationOptions(temperature=0.4),
            ),
            make_image(),
            timeout_seconds=30,
        )
        self.assertTrue(self.model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(self.model.generate.call_args.kwargs["temperature"], 0.4)

    def test_large_prompt_rejected_before_model_execution(self):
        provider = SmolVLMProvider(self.config, self.snapshot)
        self.processor.return_value["input_ids"].shape = (1, 2049)
        with self.assertRaises(GenerationLimitError):
            provider.generate(
                VisionGenerationRequest(prompt="Describe"),
                make_image(),
                timeout_seconds=30,
            )
        self.model.generate.assert_not_called()

    def test_unknown_model_or_revision_rejected(self):
        with self.assertRaises(GenerationConfigError):
            SmolVLMProvider(
                ModelConfig(provider=PROVIDER_NAME, model="other"), self.snapshot
            )
        with self.assertRaises(GenerationConfigError):
            SmolVLMProvider(self.config, Path("wrong-revision"))
        self.loader.assert_not_called()

    def test_close(self):
        provider = SmolVLMProvider(self.config, self.snapshot)
        provider.close()
        provider.close()
        with self.assertRaises(ProviderUnavailableError):
            provider.generate(
                VisionGenerationRequest(prompt="Describe"),
                make_image(),
                timeout_seconds=30,
            )

    def test_download_is_opt_in_and_selective(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / MODEL_REVISION
            path.mkdir()
            (path / "model.safetensors").touch()
            hub = MagicMock()
            hub.snapshot_download.return_value = str(path)
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                self.assertEqual(resolve_snapshot(), path)
                args = hub.snapshot_download.call_args.kwargs
                self.assertTrue(args["local_files_only"])
                self.assertEqual(args["revision"], MODEL_REVISION)
                self.assertEqual(args["allow_patterns"], list(MODEL_FILES))
                self.assertFalse(any("onnx" in name for name in MODEL_FILES))
                resolve_snapshot(allow_download=True)
                self.assertFalse(
                    hub.snapshot_download.call_args.kwargs["local_files_only"]
                )
