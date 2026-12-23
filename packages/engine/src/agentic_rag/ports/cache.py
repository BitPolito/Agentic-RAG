"""Port for answer caches."""

from typing import Protocol, runtime_checkable

from agentic_rag.types import Namespace


@runtime_checkable
class Cache(Protocol):
    """Answers to earlier queries. The caller serialises the value."""

    def version(self, namespace: Namespace) -> str:
        """Return the current version of the namespace. Read it before retrieval."""

    def get(self, namespace: Namespace, kind: str, query: str) -> str | None:
        """Return the value of this kind stored for this query or an equivalent one, else None."""

    def put(self, namespace: Namespace, kind: str, query: str, value: str, *, version: str) -> None:
        """Store the value. It is never returned if the namespace has changed version."""

    def drop(self, namespace: Namespace) -> None:
        """Forget every entry of the namespace, of every kind, and start a new version."""
