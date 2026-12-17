"""Offline regression tests for the pinned text adapter; no model downloads."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from visual_asset_intelligence.generation.config import GenerationSettings, ModelConfig
from visual_asset_intelligence.generation.errors import (
    GenerationConfigError,
    GenerationLimitError,
    InvalidProviderOutputError,
    ProviderUnavailableError,
)
from visual_asset_intelligence.generation.qwen import (
    JSON_INSTRUCTION,
    MODEL_FILES,
    MODEL_ID,
    MODEL_REVISION,
    PROVIDER_NAME,
    QwenTextProvider,
    resolve_snapshot,
)
from visual_asset_intelligence.generation.registry import default_registry
from visual_asset_intelligence.generation.service import GenerationService
from visual_asset_intelligence.schemas.generation import (
    ChatMessage,
    GenerationOptions,
    TextGenerationRequest,
)


def request(fmt="text", temperature=0):
    return TextGenerationRequest(
        messages=(
            ChatMessage(role="system", content="Use only given facts."),
            ChatMessage(role="user", content="Return the count."),
        ),
        options=GenerationOptions(
            output_format=fmt, max_output_tokens=16, temperature=temperature
        ),
    )


class QwenProviderTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(provider=PROVIDER_NAME, model=MODEL_ID)
        self.snapshot = Path("cache") / MODEL_REVISION
        self.torch = MagicMock()
        self.tokenizer = MagicMock()
        self.model = MagicMock()
        self.tokenizer.apply_chat_template.return_value = "prompt"
        self.tokenizer.return_value = {"input_ids": SimpleNamespace(shape=(1, 100))}
        self.generated = SimpleNamespace(shape=(6,))
        self.model.generate.return_value.__getitem__.return_value = self.generated
        self.tokenizer.decode.return_value = "  Three. "
        patcher = patch(
            "visual_asset_intelligence.generation.qwen._load_runtime",
            return_value=(self.torch, self.tokenizer, self.model),
        )
        self.loader = patcher.start()
        self.addCleanup(patcher.stop)

    def test_generation_only_decodes_new_tokens(self):
        provider = QwenTextProvider(self.config, self.snapshot)
        result = provider.generate(request(), timeout_seconds=30)
        self.assertEqual(result.text, "Three.")
        self.assertEqual(result.usage.input_tokens, 100)
        self.assertEqual(result.usage.output_tokens, 6)
        self.model.generate.return_value.__getitem__.assert_called_once_with(
            (0, slice(100, None))
        )
        self.tokenizer.decode.assert_called_once_with(
            self.generated, skip_special_tokens=True
        )
        self.assertFalse(self.model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(self.model.generate.call_args.kwargs["max_new_tokens"], 16)

    def test_json_instruction_does_not_mutate_request(self):
        provider = QwenTextProvider(self.config, self.snapshot)
        req = request("json")
        provider.generate(req, timeout_seconds=30)
        messages = self.tokenizer.apply_chat_template.call_args.args[0]
        self.assertIn(JSON_INSTRUCTION, messages[0]["content"])
        self.assertEqual(req.messages[0].content, "Use only given facts.")

    def test_json_system_message_inserted_when_absent(self):
        provider = QwenTextProvider(self.config, self.snapshot)
        req = TextGenerationRequest(
            messages=(ChatMessage(role="user", content="Return an object."),),
            options=GenerationOptions(output_format="json"),
        )
        provider.generate(req, timeout_seconds=30)
        messages = self.tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], JSON_INSTRUCTION)

    def test_sampling_options(self):
        provider = QwenTextProvider(self.config, self.snapshot)
        provider.generate(request(temperature=0.4), timeout_seconds=30)
        self.assertTrue(self.model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(self.model.generate.call_args.kwargs["temperature"], 0.4)

    def test_input_limit_prevents_inference(self):
        provider = QwenTextProvider(self.config, self.snapshot)
        self.tokenizer.return_value["input_ids"].shape = (1, 2049)
        with self.assertRaises(GenerationLimitError):
            provider.generate(request(), timeout_seconds=30)
        self.model.generate.assert_not_called()

    def test_output_budget_enforced(self):
        provider = QwenTextProvider(self.config, self.snapshot)
        self.generated.shape = (17,)
        with self.assertRaises(GenerationLimitError):
            provider.generate(request(), timeout_seconds=30)

    def test_wrong_model_or_revision_fails_before_load(self):
        with self.assertRaises(GenerationConfigError):
            QwenTextProvider(
                ModelConfig(provider=PROVIDER_NAME, model="unknown"), self.snapshot
            )
        with self.assertRaises(GenerationConfigError):
            QwenTextProvider(self.config, Path("wrong-revision"))
        self.loader.assert_not_called()

    def test_close_releases_adapter(self):
        provider = QwenTextProvider(self.config, self.snapshot)
        provider.close()
        provider.close()
        with self.assertRaises(ProviderUnavailableError):
            provider.generate(request(), timeout_seconds=30)

    def test_download_is_selective_and_opt_in(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / MODEL_REVISION
            path.mkdir()
            for name in MODEL_FILES:
                (path / name).touch()
            hub = MagicMock()
            hub.snapshot_download.return_value = str(path)
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                self.assertEqual(resolve_snapshot(), path)
                args = hub.snapshot_download.call_args.kwargs
                self.assertTrue(args["local_files_only"])
                self.assertEqual(args["revision"], MODEL_REVISION)
                self.assertEqual(args["allow_patterns"], list(MODEL_FILES))
                resolve_snapshot(allow_download=True)
                self.assertFalse(
                    hub.snapshot_download.call_args.kwargs["local_files_only"]
                )
                (path / "tokenizer.json").unlink()
                with self.assertRaises(ProviderUnavailableError):
                    resolve_snapshot()

    def test_registry_configuration_is_lazy(self):
        service = GenerationService(
            GenerationSettings(text=self.config), default_registry()
        )
        status = service.configuration()
        self.assertEqual(status.text.status, "registered")
        self.assertEqual(status.text.kind, "local")
        self.assertEqual(status.vision.status, "disabled")
        self.loader.assert_not_called()
        service.close()

    def test_structured_service_accepts_object_and_rejects_prose(self):
        with patch(
            "visual_asset_intelligence.generation.registry.resolve_qwen_snapshot",
            return_value=self.snapshot,
        ) as snapshot:
            service = GenerationService(GenerationSettings(text=self.config))
            self.addCleanup(service.close)
            self.tokenizer.decode.return_value = '{"count": 3}'
            result = service.generate_text(request("json"))
            self.assertEqual(result.structured, {"count": 3})
            self.assertEqual(result.provenance.kind, "local")
            self.tokenizer.decode.return_value = 'Here is JSON: {"count": 3}'
            with self.assertRaises(InvalidProviderOutputError):
                service.generate_text(request("json"))
            snapshot.assert_called_once_with(model_id=MODEL_ID, allow_download=False)
            self.loader.assert_called_once_with(self.snapshot)
