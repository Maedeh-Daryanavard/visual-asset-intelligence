"""Dedicated document-only Qdrant collections and verified embedding artifacts."""

import hashlib
import os
import re
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from visual_asset_intelligence.rag.benchmark import resolve_benchmark
from visual_asset_intelligence.rag.corpus import (
    canonical_json,
    digest,
    load_source_names,
    read_json,
    verify_corpus,
    write_json,
)
from visual_asset_intelligence.rag.text_embeddings import (
    DIMENSION,
    ENCODING,
    validate_vectors,
)

COLLECTION_PREFIX = "rag_docs_"
_COLLECTION = re.compile(r"rag_docs_[a-f0-9]{64}")


def load_verified_inputs(artifact_dir, sources, questions, root=Path(".")):
    raw = read_json(artifact_dir / "corpus.json")
    config = raw["chunking"]
    corpus = verify_corpus(
        raw,
        root,
        load_source_names(sources),
        max_chars=config["max_chars"],
        overlap_chars=config["overlap_chars"],
    )
    benchmark = resolve_benchmark(corpus, read_json(questions))
    if canonical_json(benchmark) != canonical_json(
        read_json(artifact_dir / "benchmark.json")
    ):
        raise ValueError("Benchmark is stale or modified.")
    return corpus, benchmark


def identity(corpus):
    contract = {
        "schema_version": "rag-index-v1",
        "corpus_sha256": corpus["corpus_sha256"],
        "encoder": ENCODING,
        "chunk_ids": [chunk["chunk_id"] for chunk in corpus["chunks"]],
    }
    return {**contract, "index_sha256": digest(canonical_json(contract))}


def collection_name(contract):
    return COLLECTION_PREFIX + contract["index_sha256"]


def point_id(chunk_id):
    return str(uuid5(NAMESPACE_URL, "vai-rag-chunk:" + chunk_id))


def _file_sha256(path):
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Embedding cache exceeds the size cap.")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_paths(artifact_dir, contract):
    folder = artifact_dir / "indexes" / contract["index_sha256"]
    return folder / "vectors.npy", folder / "manifest.json"


def save_vectors(artifact_dir, contract, matrix, audit):
    validate_vectors(matrix, len(contract["chunk_ids"]))
    vectors, manifest = cache_paths(artifact_dir, contract)
    if vectors.exists() or manifest.exists():
        raise ValueError("Refusing to overwrite an existing embedding cache.")
    vectors.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=vectors.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, matrix, allow_pickle=False)
        os.replace(temporary, vectors)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    write_json(
        manifest,
        {
            **contract,
            "vectors_sha256": _file_sha256(vectors),
            "token_audit": audit,
        },
    )


def load_vectors(artifact_dir, contract):
    vectors, manifest = cache_paths(artifact_dir, contract)
    metadata = read_json(manifest)
    if any(metadata.get(key) != value for key, value in contract.items()):
        raise ValueError("Embedding cache provenance mismatch.")
    if metadata.get("vectors_sha256") != _file_sha256(vectors):
        raise ValueError("Embedding cache file hash mismatch.")
    matrix = np.load(vectors, allow_pickle=False)
    return validate_vectors(matrix, len(contract["chunk_ids"])), metadata["token_audit"]


def open_document_client(artifact_dir):
    """Use a fixed child directory; never open the existing image storage."""
    from qdrant_client import QdrantClient

    path = artifact_dir / "document_vector_store"
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise ValueError("Linked document storage is not supported.")
    client = QdrantClient(path=str(path))
    try:
        collections = client.get_collections().collections
        if any(not _COLLECTION.fullmatch(c.name) for c in collections):
            raise ValueError("Non-document collections found in document storage.")
        return client
    except Exception:
        client.close()
        raise


def _check_collection(client, name):
    from qdrant_client import models

    config = client.get_collection(name).config.params.vectors
    if (
        not isinstance(config, models.VectorParams)
        or config.size != DIMENSION
        or config.distance != models.Distance.COSINE
    ):
        raise ValueError("Incompatible document collection.")


def _payload(contract, chunk_id):
    return {"chunk_id": chunk_id, "index_sha256": contract["index_sha256"]}


def inspect_collection(client, contract, matrix, *, require_complete=True):
    """Validate all point IDs, provenance and stored vectors against the cache."""
    validate_vectors(matrix, len(contract["chunk_ids"]))
    name = collection_name(contract)
    _check_collection(client, name)
    expected = {point_id(i): n for n, i in enumerate(contract["chunk_ids"])}
    seen = set()
    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=name,
            limit=64,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        for record in records:
            key = str(record.id)
            if key not in expected or key in seen:
                raise ValueError("Unexpected or duplicate document point.")
            n = expected[key]
            if record.payload != _payload(contract, contract["chunk_ids"][n]):
                raise ValueError("Stored point provenance mismatch.")
            vector = np.asarray(record.vector, dtype=np.float32)
            if vector.shape != (DIMENSION,) or not np.allclose(
                vector, matrix[n], rtol=1e-5, atol=1e-5
            ):
                raise ValueError("Stored document vector mismatch.")
            seen.add(key)
        if offset is None:
            break
    if client.count(collection_name=name, exact=True).count != len(seen):
        raise ValueError("Document index count mismatch.")
    if require_complete and seen != set(expected):
        raise ValueError("Document collection is incomplete.")
    return seen


def ensure_document_index(client, contract, matrix):
    from qdrant_client import models

    validate_vectors(matrix, len(contract["chunk_ids"]))
    name = collection_name(contract)
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=DIMENSION, distance=models.Distance.COSINE
            ),
        )
    seen = inspect_collection(client, contract, matrix, require_complete=False)
    missing = [
        (n, chunk_id)
        for n, chunk_id in enumerate(contract["chunk_ids"])
        if point_id(chunk_id) not in seen
    ]
    for start in range(0, len(missing), 64):
        client.upsert(
            collection_name=name,
            points=[
                models.PointStruct(
                    id=point_id(chunk_id),
                    vector=matrix[n].tolist(),
                    payload=_payload(contract, chunk_id),
                )
                for n, chunk_id in missing[start : start + 64]
            ],
            wait=True,
        )
    inspect_collection(client, contract, matrix)
    return {"collection": name, "existing": len(seen), "inserted": len(missing)}


def dense_rank(client, contract, query_vector, matrix):
    """Exact Qdrant search against the whole small corpus; verify cosine scores."""
    from qdrant_client import models

    validate_vectors(query_vector.reshape(1, -1), 1)
    scores = matrix @ query_vector
    expected = {
        point_id(i): (i, float(scores[n])) for n, i in enumerate(contract["chunk_ids"])
    }
    result = client.query_points(
        collection_name=collection_name(contract),
        query=query_vector.tolist(),
        limit=len(expected),
        search_params=models.SearchParams(exact=True),
        with_payload=True,
        with_vectors=False,
    ).points
    seen = set()
    ranked = []
    for point in result:
        key = str(point.id)
        if key not in expected or key in seen:
            raise ValueError("Unexpected query result identity.")
        chunk_id, score = expected[key]
        if point.payload != _payload(contract, chunk_id) or not np.isclose(
            point.score, score, rtol=1e-4, atol=1e-5
        ):
            raise ValueError("Query score or provenance mismatch.")
        ranked.append((chunk_id, float(point.score)))
        seen.add(key)
    if seen != set(expected):
        raise ValueError("Incomplete exact search.")
    return sorted(ranked, key=lambda row: (-row[1], row[0]))
