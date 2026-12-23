"""Exact-match answer cache."""

from agentic_rag.types import Namespace


class DictCache:
    """Cache that finds a value only for the identical query."""

    def __init__(self) -> None:
        """Start empty."""
        self._values: dict[Namespace, dict[str, str]] = {}

    def get(self, namespace: Namespace, query: str) -> str | None:
        """Return the value stored for this query, else None."""
        return self._values.get(namespace, {}).get(query)

    def put(self, namespace: Namespace, query: str, value: str) -> None:
        """Store the value for this query."""
        self._values.setdefault(namespace, {})[query] = value

    def drop(self, namespace: Namespace) -> None:
        """Remove every entry of the namespace."""
        self._values.pop(namespace, None)
