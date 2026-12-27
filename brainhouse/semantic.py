"""Optional local encoders and a per-connection, in-memory semantic index."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

Encoder = Callable[[list[str]], Iterable[Iterable[float]]]


class LocalEncoder:
    """Lazy CPU inference from a trusted, locally provisioned SentenceTransformer."""

    def __init__(self, directory: str | Path):
        self._directory = Path(directory)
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


def _unit(values: Iterable[float]) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError("Invalid embedding")
    return tuple(x / norm for x in vector)


class SemanticIndex:
    """Cache only document vectors. Never share a cache across apartments."""

    def __init__(self, encoder: Encoder):
        self._encode = encoder
        self._vectors: dict[tuple[int, str], tuple[float, ...]] = {}

    def similarities(self, query: str, documents: Sequence[tuple[int, str]]) -> list[float]:
        missing = [doc for doc in documents if doc not in self._vectors]
        batch = [query, *(text for _, text in missing)]
        vectors = [_unit(v) for v in self._encode(batch)]
        if len(vectors) != len(batch):
            raise ValueError("Unexpected embedding count")
        query_vector = vectors[0]
        pending = dict(zip(missing, vectors[1:], strict=True))
        scores = []
        for doc in documents:
            vector = pending[doc] if doc in pending else self._vectors[doc]
            scores.append(sum(a * b for a, b in zip(query_vector, vector, strict=True)))
        self._vectors.update(pending)
        return scores

    def clear(self):
        self._vectors.clear()
