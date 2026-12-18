"""Pinned CPU MiniLM encoder with explicit token-window aggregation."""

from pathlib import Path

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)
DIMENSION = 384
MAX_TOKENS = 256
MIN_RAM_GIB = 2.0
ENCODING = {
    "model": MODEL_ID,
    "revision": MODEL_REVISION,
    "dimension": DIMENSION,
    "max_tokens": MAX_TOKENS,
    "pooling": "masked-mean-then-token-weighted-window-mean-v1",
    "dtype": "float32",
    "normalized": True,
}


def resolve_snapshot(*, allow_download=False) -> Path:
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_files_only=not allow_download,
            allow_patterns=list(MODEL_FILES),
            max_workers=1,
        )
    )
    if path.name != MODEL_REVISION or not all(
        (path / name).is_file() for name in MODEL_FILES
    ):
        raise RuntimeError("The pinned MiniLM snapshot is incomplete or mismatched.")
    return path


def require_resources():
    import psutil

    available = psutil.virtual_memory().available / 1024**3
    if available < MIN_RAM_GIB:
        raise RuntimeError("Less than 2 GiB available RAM. Close other applications.")
    return available


def validate_vectors(vectors, count):
    if (
        not isinstance(vectors, np.ndarray)
        or vectors.dtype != np.float32
        or vectors.shape != (count, DIMENSION)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    ):
        raise ValueError("Invalid normalized float32 MiniLM vectors.")
    return vectors


def token_windows(token_ids, capacity):
    if type(capacity) is not int or capacity <= 0 or not token_ids:
        raise ValueError("Invalid token window input.")
    return [token_ids[i : i + capacity] for i in range(0, len(token_ids), capacity)]


def aggregate_windows(vectors, owners, weights, count):
    """Combine unit window vectors, then normalize each passage again."""
    validate_vectors(vectors, len(owners))
    if (
        len(owners) != len(weights)
        or any(type(i) is not int or not 0 <= i < count for i in owners)
        or any(type(weight) is not int or weight <= 0 for weight in weights)
    ):
        raise ValueError("Invalid window ownership or weights.")
    aggregated = np.zeros((count, DIMENSION), dtype=np.float64)
    totals = np.zeros(count, dtype=np.float64)
    for vector, index, weight in zip(vectors, owners, weights, strict=True):
        aggregated[index] += vector.astype(np.float64) * weight
        totals[index] += weight
    if np.any(totals == 0):
        raise ValueError("Missing token windows.")
    aggregated /= totals[:, None]
    norms = np.linalg.norm(aggregated, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError("Degenerate pooled passage vector.")
    return validate_vectors((aggregated / norms[:, None]).astype(np.float32), count)


class MiniLMEncoder:
    """Load only the pinned local safetensors weights after resource checks."""

    def __init__(self, *, allow_download=False, threads=4):
        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError("threads must be between 1 and 8.")
        require_resources()
        snapshot = resolve_snapshot(allow_download=allow_download)
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer

        require_resources()
        torch.set_num_threads(threads)
        self.torch = torch
        self.runtime_versions = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "threads": threads,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModel.from_pretrained(
                str(snapshot),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=torch.float32,
            )
            .to("cpu")
            .eval()
        )
        if self.model.config.hidden_size != DIMENSION:
            raise ValueError("Unexpected MiniLM embedding dimension.")

    def encode(self, texts, *, batch_size=8):
        if (
            not isinstance(texts, list)
            or not texts
            or len(texts) > 4096
            or any(
                not isinstance(t, str) or not t.strip() or len(t) > 1600 for t in texts
            )
        ):
            raise ValueError("Expected a bounded nonempty text batch.")
        if type(batch_size) is not int or not 1 <= batch_size <= 32:
            raise ValueError("batch_size must be between 1 and 32.")
        capacity = MAX_TOKENS - self.tokenizer.num_special_tokens_to_add(pair=False)
        encodings = self.tokenizer(texts, add_special_tokens=False, truncation=False)
        prepared = []
        owners = []
        weights = []
        lengths = []
        for index, ids in enumerate(encodings["input_ids"]):
            lengths.append(len(ids))
            for window in token_windows(ids, capacity):
                # Prepare special tokens independently for every full window.
                item = self.tokenizer.prepare_for_model(
                    window,
                    add_special_tokens=True,
                    truncation=False,
                    return_attention_mask=True,
                )
                if len(item["input_ids"]) > MAX_TOKENS:
                    raise RuntimeError("Token window exceeds the encoder input cap.")
                prepared.append(item)
                owners.append(index)
                weights.append(len(window))
        vectors = []
        torch = self.torch
        with torch.inference_mode():
            for start in range(0, len(prepared), batch_size):
                batch = self.tokenizer.pad(
                    prepared[start : start + batch_size],
                    padding=True,
                    return_tensors="pt",
                )
                output = self.model(**batch).last_hidden_state
                attention = batch["attention_mask"].unsqueeze(-1).to(output.dtype)
                summed = (output * attention).sum(dim=1)
                mean = summed / attention.sum(dim=1).clamp(min=1)
                normalized = torch.nn.functional.normalize(mean, p=2, dim=1)
                vectors.append(normalized.cpu().numpy().astype(np.float32, copy=False))
        matrix = aggregate_windows(np.concatenate(vectors), owners, weights, len(texts))
        audit = {
            "input_count": len(texts),
            "runtime": self.runtime_versions,
            "max_content_tokens": max(lengths),
            "multi_window_inputs": sum(length > capacity for length in lengths),
            "window_count": len(prepared),
            "overflows_truncated": 0,
        }
        return matrix, audit

    def close(self):
        self.model = None
        self.tokenizer = None
