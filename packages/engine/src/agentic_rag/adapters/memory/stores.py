"""Vector store, lexical index and parent store backed by dictionaries."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from threading import Lock
from typing import Generic, TypeVar

from agentic_rag.errors import IndexNotFound
from agentic_rag.types import Chunk, Namespace, ParentChunk, ScoredChunk, Vector

T = TypeVar("T")

# The usual BM25 constants: term frequency saturation and length normalisation.
K1 = 1.5
B = 0.75


class _Documents(Generic[T]):
    """Records grouped by namespace and document."""

    def __init__(self) -> None:
        """Start empty."""
        self._namespaces: dict[Namespace, dict[str, list[T]]] = {}
        self._lock = Lock()

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove everything stored for one document."""
        with self._lock:
            self._namespaces.get(namespace, {}).pop(doc_id, None)

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""
        with self._lock:
            self._namespaces.pop(namespace, None)

    def _write(
        self,
        namespace: Namespace,
        doc_id: str,
        chunks: Sequence[Chunk] | Sequence[ParentChunk],
        records: list[T],
    ) -> None:
        for chunk in chunks:
            if (chunk.namespace, chunk.doc_id) != (namespace, doc_id):
                raise ValueError(f"{chunk.id!r} does not belong to {doc_id!r} in {namespace!r}")
        with self._lock:
            self._namespaces.setdefault(namespace, {})[doc_id] = records

    def _read(self, namespace: Namespace) -> list[T]:
        with self._lock:
            if namespace not in self._namespaces:
                raise IndexNotFound(f"namespace {namespace!r} does not exist", backend="memory")
            documents = self._namespaces[namespace].values()
            return [record for records in documents for record in records]


def _top(hits: list[ScoredChunk], k: int, doc_ids: AbstractSet[str] | None) -> list[ScoredChunk]:
    if k < 0:
        raise ValueError(f"k must not be negative, got {k}")
    allowed = [hit for hit in hits if doc_ids is None or hit.chunk.doc_id in doc_ids]
    return sorted(allowed, key=lambda hit: hit.score, reverse=True)[:k]


def _cosine(left: Vector, right: Vector) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norms = math.hypot(*left) * math.hypot(*right)
    return dot / norms if norms else 0.0


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class InMemoryVectorStore(_Documents[tuple[Chunk, Vector]]):
    """Compares the query with every vector."""

    def replace(
        self,
        namespace: Namespace,
        doc_id: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Vector],
    ) -> None:
        """Make these the only chunks of the document."""
        self._write(namespace, doc_id, chunks, list(zip(chunks, vectors, strict=True)))

    def search(
        self,
        namespace: Namespace,
        vector: Vector,
        k: int,
        *,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        """Return up to k chunks by descending cosine similarity."""
        records = self._read(namespace)
        hits = [ScoredChunk(chunk, _cosine(vector, stored)) for chunk, stored in records]
        return _top(hits, k, doc_ids)


class InMemoryLexicalIndex(_Documents[Chunk]):
    """BM25 computed on the whole namespace at each search."""

    def replace(self, namespace: Namespace, doc_id: str, chunks: Sequence[Chunk]) -> None:
        """Make these the only chunks of the document."""
        self._write(namespace, doc_id, chunks, list(chunks))

    def search(
        self,
        namespace: Namespace,
        query: str,
        k: int,
        *,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        """Return up to k chunks that share a word with the query, best first."""
        chunks = self._read(namespace)
        counts = [Counter(_words(chunk.text)) for chunk in chunks]
        average = sum(count.total() for count in counts) / max(len(chunks), 1)
        scores = [0.0] * len(chunks)
        for word in set(_words(query)):
            matches = [index for index, count in enumerate(counts) if word in count]
            rarity = math.log(1 + (len(chunks) - len(matches) + 0.5) / (len(matches) + 0.5))
            for index in matches:
                frequency = counts[index][word]
                length = counts[index].total() / average
                scores[index] += (
                    rarity * frequency * (K1 + 1) / (frequency + K1 * (1 - B + B * length))
                )
        hits = [ScoredChunk(chunk, score) for chunk, score in zip(chunks, scores, strict=True)]
        return _top([hit for hit in hits if hit.score > 0], k, doc_ids)


class InMemoryParentStore(_Documents[ParentChunk]):
    """Parent chunks, looked up by id."""

    def replace(self, namespace: Namespace, doc_id: str, parents: Sequence[ParentChunk]) -> None:
        """Make these the only parents of the document."""
        self._write(namespace, doc_id, parents, list(parents))

    def get_many(self, namespace: Namespace, ids: Sequence[str]) -> dict[str, ParentChunk]:
        """Return the parents found, keyed by id."""
        try:
            parents = self._read(namespace)
        except IndexNotFound:
            return {}
        wanted = set(ids)
        return {parent.id: parent for parent in parents if parent.id in wanted}
