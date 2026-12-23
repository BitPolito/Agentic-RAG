"""Port for answer caches."""

from typing import Protocol, runtime_checkable

from agentic_rag.types import Namespace


@runtime_checkable
class Cache(Protocol):
    """Answers to earlier queries. The caller serialises the value."""

    def get(self, namespace: Namespace, query: str) -> str | None:
        """Return the value stored for this query or an equivalent one, else None."""

    def put(self, namespace: Namespace, query: str, value: str) -> None:
        """Store the value for this query."""

    def drop(self, namespace: Namespace) -> None:
        """Remove every entry of the namespace."""
