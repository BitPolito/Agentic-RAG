"""Vector store, lexical index and parent store backed by dictionaries."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

from agentic_rag.adapters._documents import DocumentStore, top_hits
from agentic_rag.errors import IndexNotFound
from agentic_rag.types import Chunk, Namespace, ParentChunk, ScoredChunk, Vector

# The usual BM25 constants: term frequency saturation and length normalisation.
K1 = 1.5
B = 0.75


def _cosine(left: Vector, right: Vector) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norms = math.hypot(*left) * math.hypot(*right)
    return dot / norms if norms else 0.0


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class InMemoryVectorStore(DocumentStore[tuple[Chunk, Vector]]):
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
        return top_hits(hits, k, doc_ids)


class InMemoryLexicalIndex(DocumentStore[Chunk]):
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
        return top_hits([hit for hit in hits if hit.score > 0], k, doc_ids)


class InMemoryParentStore(DocumentStore[ParentChunk]):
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
