"""Exact-match answer cache."""

from uuid import uuid4

from agentic_rag.types import Namespace


class DictCache:
    """Cache that finds a value only for the identical query."""

    def __init__(self) -> None:
        """Start empty."""
        self._versions: dict[Namespace, str] = {}
        self._values: dict[tuple[Namespace, str, str, str], str] = {}

    def version(self, namespace: Namespace) -> str:
        """Return the current version of the namespace."""
        return self._versions.setdefault(namespace, uuid4().hex)

    def get(self, namespace: Namespace, kind: str, query: str) -> str | None:
        """Return the value of this kind stored for this query, else None."""
        return self._values.get((namespace, self.version(namespace), kind, query))

    def put(self, namespace: Namespace, kind: str, query: str, value: str, *, version: str) -> None:
        """Store the value, unless the namespace has changed version."""
        if version == self.version(namespace):
            self._values[namespace, version, kind, query] = value

    def drop(self, namespace: Namespace) -> None:
        """Forget every entry of the namespace and start a new version."""
        self._versions.pop(namespace, None)
        for key in [key for key in list(self._values) if key[0] == namespace]:
            self._values.pop(key, None)
