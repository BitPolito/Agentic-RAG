"""Port for dense indexes."""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Protocol, runtime_checkable

from agentic_rag.types import Chunk, Namespace, ScoredChunk, Vector


@runtime_checkable
class VectorStore(Protocol):
    """Dense index of chunks."""

    def replace(
        self,
        namespace: Namespace,
        doc_id: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Vector],
    ) -> None:
        """Make these the only chunks of the document, creating the namespace if needed.

        Raises:
            ValueError: If a chunk belongs to another namespace or document, or if chunks
                and vectors differ in number.
        """

    def search(
        self,
        namespace: Namespace,
        vector: Vector,
        k: int,
        *,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        """Return up to k chunks by descending cosine similarity.

        Args:
            namespace: Namespace to search.
            vector: Query vector.
            k: Maximum number of chunks.
            doc_ids: Documents to search, applied before the top k are chosen. None means
                the whole namespace, an empty set matches nothing.

        Raises:
            IndexNotFound: If the namespace was never written, or was dropped.
        """

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove every chunk of one document."""

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""
