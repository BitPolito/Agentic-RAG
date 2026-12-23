"""Records kept in dictionaries, shared by the stores that live in memory."""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from threading import Lock
from typing import Generic, TypeVar

from agentic_rag.errors import IndexNotFound
from agentic_rag.types import Chunk, Namespace, ParentChunk, ScoredChunk

T = TypeVar("T")


class DocumentStore(Generic[T]):
    """Records grouped by namespace and document.

    Attributes:
        backend: Name given in the errors.
    """

    backend = "memory"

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
        check_owner(namespace, doc_id, chunks)
        with self._lock:
            self._namespaces.setdefault(namespace, {})[doc_id] = records

    def _read(self, namespace: Namespace) -> list[T]:
        with self._lock:
            if namespace not in self._namespaces:
                raise IndexNotFound(f"namespace {namespace!r} does not exist", backend=self.backend)
            documents = self._namespaces[namespace].values()
            return [record for records in documents for record in records]


def check_owner(
    namespace: Namespace, doc_id: str, chunks: Sequence[Chunk] | Sequence[ParentChunk]
) -> None:
    """Raise ValueError if a chunk belongs to another namespace or document."""
    for chunk in chunks:
        if (chunk.namespace, chunk.doc_id) != (namespace, doc_id):
            raise ValueError(f"{chunk.id!r} does not belong to {doc_id!r} in {namespace!r}")


def top_hits(
    hits: list[ScoredChunk], k: int, doc_ids: AbstractSet[str] | None
) -> list[ScoredChunk]:
    """Return the k best hits in these documents. Ties go by chunk id, not by ingestion order."""
    if k < 0:
        raise ValueError(f"k must not be negative, got {k}")
    allowed = [hit for hit in hits if doc_ids is None or hit.chunk.doc_id in doc_ids]
    return sorted(allowed, key=lambda hit: (-hit.score, hit.chunk.id))[:k]
