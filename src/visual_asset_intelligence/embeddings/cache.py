"""Versioned, content-addressed embedding cache."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def configuration_hash(configuration: dict) -> str:
    """Fingerprint a model and preprocessing configuration."""
    payload = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_vector(
    vector: np.ndarray,
    dimension: int,
) -> np.ndarray:
    """Validate embedding shape, values and normalization."""
    vector = np.asarray(vector, dtype=np.float32)

    if vector.shape != (dimension,):
        raise ValueError("Invalid embedding shape.")

    if not np.isfinite(vector).all():
        raise ValueError("Non-finite embedding values.")

    if not np.isclose(
        np.linalg.norm(vector),
        1.0,
        atol=1e-4,
    ):
        raise ValueError("Embedding is not normalized.")

    return vector


class EmbeddingCache:
    """Persist validated embeddings for incremental processing."""

    def __init__(
        self,
        root: Path,
        configuration: dict,
        dimension: int,
    ):
        if dimension <= 0:
            raise ValueError("Invalid embedding dimension.")

        self.dimension = dimension

        self.namespace = configuration_hash(
            {
                **configuration,
                "embedding_dim": dimension,
                "cache_format_version": 1,
            }
        )

        self.directory = root / self.namespace

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    def path_for(self, asset_id: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{64}", asset_id):
            raise ValueError("Invalid asset ID.")

        return self.directory / f"{asset_id}.npz"

    def get(
        self,
        asset_id: str,
    ) -> tuple[np.ndarray, str] | None:
        path = self.path_for(asset_id)

        if not path.is_file():
            return None

        try:
            with np.load(path, allow_pickle=False) as record:
                vector = validate_vector(
                    record["vector"],
                    self.dimension,
                )

                extracted_at = str(record["extracted_at"].item())

                checksum = str(record["checksum"].item())

                stored_id = str(record["asset_id"].item())

                namespace = str(record["namespace"].item())

            actual_checksum = hashlib.sha256(vector.tobytes()).hexdigest()

            if checksum != actual_checksum:
                return None

            if stored_id != asset_id:
                return None

            if namespace != self.namespace:
                return None

            return vector, extracted_at

        except Exception:
            # An unreadable cache entry is treated as a cache miss.
            return None

    def put(
        self,
        asset_id: str,
        vector: np.ndarray,
        extracted_at: str,
    ) -> None:
        path = self.path_for(asset_id)

        vector = validate_vector(
            vector,
            self.dimension,
        )

        checksum = hashlib.sha256(vector.tobytes()).hexdigest()

        temporary_path = None

        try:
            with NamedTemporaryFile(
                dir=self.directory,
                suffix=".npz",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)

                np.savez(
                    file,
                    vector=vector,
                    extracted_at=extracted_at,
                    checksum=checksum,
                    asset_id=asset_id,
                    namespace=self.namespace,
                )

            temporary_path.replace(path)

        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
