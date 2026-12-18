"""Deterministic, bounded text ingestion with exact source locations."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath

SCHEMA_VERSION = "rag-corpus-v1"
CHUNK_VERSION = "character-boundary-v1"
MAX_DOCUMENTS = 64
MAX_DOCUMENT_BYTES = 256 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024
MAX_CHUNKS = 4096
MAX_ARTIFACT_BYTES = 16 * 1024 * 1024


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def bounded_text(path: Path, limit: int) -> str:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"File exceeds the byte limit: {path.name}")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    if any(ord(char) < 32 and char not in "\n\t" for char in text):
        raise ValueError(f"Unsupported control character: {path.name}")
    return text


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path, *, limit: int = MAX_ARTIFACT_BYTES):
    return json.loads(bounded_text(path, limit), object_pairs_hook=_unique_pairs)


def _source_path(root: Path, name: str) -> Path:
    if (
        not isinstance(name, str)
        or not name
        or len(name) > 240
        or "\\" in name
        or ":" in name
        or any(ord(char) < 32 for char in name)
    ):
        raise ValueError("Expected a bounded portable relative source path.")
    relative = PurePosixPath(name)
    if (
        relative.is_absolute()
        or relative.as_posix() != name
        or any(
            part.startswith(".") or part.endswith((" ", ".")) for part in relative.parts
        )
        or relative.suffix.lower() not in {".md", ".txt"}
    ):
        raise ValueError(f"Unsupported source path: {name}")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink() or getattr(current, "is_junction", lambda: False)():
            raise ValueError(f"Linked source paths are not supported: {name}")
    resolved = current.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Expected a regular file under the source root: {name}")
    return resolved


def load_source_names(path: Path) -> list[str]:
    value = read_json(path, limit=64 * 1024)
    if not isinstance(value, dict) or set(value) != {"sources"}:
        raise ValueError("Expected a JSON object containing only sources.")
    names = value["sources"]
    if (
        not isinstance(names, list)
        or not 1 <= len(names) <= MAX_DOCUMENTS
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise ValueError("Expected a nonempty bounded list of source names.")
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Duplicate or case-conflicting source names.")
    return sorted(names)


def _validate_config(max_chars: int, overlap_chars: int) -> None:
    if type(max_chars) is not int or not 256 <= max_chars <= 1600:
        raise ValueError("max_chars must be an integer between 256 and 1600.")
    if (
        type(overlap_chars) is not int
        or overlap_chars < 0
        or overlap_chars > max_chars // 3
    ):
        raise ValueError("overlap_chars must be at most one third of max_chars.")


def chunk_text(text: str, *, max_chars: int = 900, overlap_chars: int = 150):
    """Yield exact half-open character spans in normalized source text."""
    _validate_config(max_chars, overlap_chars)
    start = 0
    size = len(text)
    while start < size:
        end = min(start + max_chars, size)
        if end < size:
            lower = start + max_chars // 2
            # Prefer a complete line, then a word boundary. Hard cap always wins.
            newline = text.rfind("\n", lower, end)
            space = text.rfind(" ", lower, end)
            boundary = newline if newline >= lower else space
            if boundary >= lower:
                end = boundary + 1
        left = start
        right = end
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            yield left, right
        if end == size:
            break
        start = end - overlap_chars


def build_corpus(
    root: Path,
    source_names: list[str],
    *,
    max_chars: int = 900,
    overlap_chars: int = 150,
) -> dict:
    _validate_config(max_chars, overlap_chars)
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("The source root must be a directory.")
    if (
        not isinstance(source_names, list)
        or not 1 <= len(source_names) <= MAX_DOCUMENTS
        or any(not isinstance(name, str) for name in source_names)
        or len({name.casefold() for name in source_names}) != len(source_names)
    ):
        raise ValueError("Invalid source list.")
    config = {
        "algorithm": CHUNK_VERSION,
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
    }
    documents = []
    chunks = []
    total_bytes = 0
    for name in sorted(source_names):
        path = _source_path(root, name)
        text = bounded_text(path, MAX_DOCUMENT_BYTES)
        if not text.strip():
            raise ValueError(f"Empty source: {name}")
        total_bytes += len(text.encode("utf-8"))
        if total_bytes > MAX_TOTAL_BYTES:
            raise ValueError("Total corpus exceeds the byte limit.")
        sha = digest(text)
        count = 0
        for start, end in chunk_text(
            text, max_chars=max_chars, overlap_chars=overlap_chars
        ):
            chunk = {
                "source": name,
                "source_sha256": sha,
                "char_start": start,
                "char_end": end,
                "line_start": text.count("\n", 0, start) + 1,
                "line_end": text.count("\n", 0, end - 1) + 1,
                "ordinal": count,
                "text": text[start:end],
            }
            chunk["chunk_id"] = digest(
                canonical_json({"chunk": chunk, "chunking": config})
            )
            chunks.append(chunk)
            count += 1
            if len(chunks) > MAX_CHUNKS:
                raise ValueError("Corpus exceeds the chunk count limit.")
        documents.append(
            {
                "source": name,
                "source_sha256": sha,
                "character_count": len(text),
                "line_count": text.count("\n") + 1,
                "chunk_count": count,
            }
        )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "chunking": config,
        "documents": documents,
        "chunks": chunks,
    }
    return {**payload, "corpus_sha256": digest(canonical_json(payload))}


def verify_corpus(
    artifact: dict,
    root: Path,
    source_names: list[str],
    *,
    max_chars: int = 900,
    overlap_chars: int = 150,
) -> dict:
    """Rebuild from explicitly trusted source paths; reject stale/tampered evidence."""
    expected = build_corpus(
        root, source_names, max_chars=max_chars, overlap_chars=overlap_chars
    )
    if canonical_json(artifact) != canonical_json(expected):
        raise ValueError("Corpus differs from the current sources or chunk settings.")
    return expected


def write_json(path: Path, value: object) -> None:
    """Atomically publish a complete bounded JSON artifact."""
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if len(content.encode("utf-8")) > MAX_ARTIFACT_BYTES:
        raise ValueError("Artifact exceeds the JSON byte limit.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
