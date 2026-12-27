"""Optional local encoders and a per-connection, in-memory semantic index."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from numbers import Real
from pathlib import Path

Encoder = Callable[[list[str]], Iterable[Iterable[float]]]


class LocalEncoder:
    """Lazy CPU inference from a trusted, locally provisioned SentenceTransformer."""

    def __init__(self, directory: str | Path):
        # Anchor relative paths now, but keep model access lazy and retryable.
        self._directory = Path(directory).absolute()
        self._model = None

    def _load(self):
        directory = self._directory.resolve(strict=True)
        modules = json.loads((directory / "modules.json").read_text(encoding="utf-8"))
        allowed = {
            "sentence_transformers.models.Transformer",
            "sentence_transformers.models.Pooling",
            "sentence_transformers.models.Normalize",
        }
        if not modules or any(m["type"] not in allowed for m in modules):
            raise ValueError("Unsupported encoder modules")
        for module in modules:
            # Normalize has no weights and may have no folder in a cached snapshot.
            required = not module["type"].endswith(".Normalize")
            target = (directory / module["path"]).resolve(strict=required)
            if not target.is_relative_to(directory):
                raise ValueError("Module outside encoder directory")
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            str(directory),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            token=False,
            model_kwargs={"use_safetensors": True},
        )

    def __call__(self, texts: list[str]) -> Iterable[Iterable[float]]:
        if self._model is None:
            self._model = self._load()
        return self._model.encode(texts, batch_size=8, show_progress_bar=False)


def _ordered(values: Iterable) -> Iterable:
    if isinstance(values, (str, bytes, bytearray, Mapping, Set)):
        raise ValueError("Expected ordered embedding data")
    return values


def _unit(values: Iterable[float]) -> tuple[float, ...]:
    vector = []
    for value in _ordered(values):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Expected numeric embedding components")
        vector.append(float(value))
    # Scale first so even subnormal and near-maximum inputs preserve direction.
    scale = max(map(abs, vector), default=0.0)
    if not scale or not math.isfinite(scale):
        raise ValueError("Invalid embedding")
    scaled = [x / scale for x in vector]
    norm = math.hypot(*scaled)
    if not math.isfinite(norm):
        raise ValueError("Invalid embedding")
    return tuple(x / norm for x in scaled)


class SemanticIndex:
    """Cache only document vectors. Never share a cache across apartments."""

    def __init__(self, encoder: Encoder):
        self._encode = encoder
        self._vectors: dict[int, tuple[bytes, tuple[float, ...]]] = {}

    def similarities(
        self, query: str, documents: Sequence[tuple[int, str]], *, cache_updates: bool = True
    ) -> list[float]:
        # Keep a fingerprint instead of retaining a second copy of every source text.
        cached = {}
        missing = []
        batch = [query]
        for node_id, text in documents:
            fingerprint = hashlib.sha256(text.encode("utf8")).digest()
            entry = self._vectors.get(node_id)
            if entry is not None and entry[0] == fingerprint:
                cached[node_id] = entry[1]
            else:
                missing.append((node_id, fingerprint))
                batch.append(text)
        vectors = [_unit(v) for v in _ordered(self._encode(batch))]
        if len(vectors) != len(batch):
            raise ValueError("Unexpected embedding count")
        query_vector = vectors[0]
        for (node_id, _), vector in zip(missing, vectors[1:], strict=True):
            cached[node_id] = vector
        scores = [
            sum(a * b for a, b in zip(query_vector, cached[node_id], strict=True))
            for node_id, _ in documents
        ]
        if cache_updates:
            for node_id, fingerprint in missing:
                self._vectors[node_id] = (fingerprint, cached[node_id])
        return scores

    def discard(self, node_id: int) -> None:
        self._vectors.pop(node_id, None)

    def clear(self):
        self._vectors.clear()
