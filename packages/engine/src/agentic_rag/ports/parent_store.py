"""Port for parent chunk storage."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from agentic_rag.types import Namespace, ParentChunk


@runtime_checkable
class ParentStore(Protocol):
    """Parent chunks, looked up by id."""

    def replace(self, namespace: Namespace, doc_id: str, parents: Sequence[ParentChunk]) -> None:
        """Make these the only parents of the document, creating the namespace if needed.

        Raises:
            ValueError: If a parent belongs to another namespace or document.
        """

    def get_many(self, namespace: Namespace, ids: Sequence[str]) -> dict[str, ParentChunk]:
        """Return the parents found, keyed by id. Unknown ids are left out."""

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove every parent of one document."""

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""
