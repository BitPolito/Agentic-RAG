"""Vector store and parent store backed by dictionaries."""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet

from agentic_rag.adapters._documents import DocumentStore, top_hits
from agentic_rag.errors import IndexNotFound
from agentic_rag.retrieval.mmr import cosine
from agentic_rag.types import Chunk, Namespace, ParentChunk, ScoredChunk, Vector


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
        hits = [ScoredChunk(chunk, cosine(vector, stored)) for chunk, stored in records]
        return top_hits(hits, k, doc_ids)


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
