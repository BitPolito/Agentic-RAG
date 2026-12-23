"""Port for the graph of a repository. ADR-0008 explains it."""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Literal, Protocol, runtime_checkable

from agentic_rag.types import Namespace

from agentic_rag_code.types import Edge, EdgeType, Symbol


@runtime_checkable
class CodeGraphStore(Protocol):
    """Symbols of a repository and the edges between them."""

    def replace(
        self, namespace: Namespace, path: str, symbols: Sequence[Symbol], edges: Sequence[Edge]
    ) -> None:
        """Make these the only symbols and outgoing edges of the file.

        Creates the namespace if needed. If it fails, the old version is still there.

        Raises:
            ValueError: If a symbol has another path, two symbols have the same id, or the source
                of an edge is not among the symbols.
        """

    def neighbors(
        self,
        namespace: Namespace,
        symbol_id: str,
        edge_types: AbstractSet[EdgeType],
        depth: int = 1,
        *,
        direction: Literal["out", "in"] = "out",
    ) -> list[Symbol]:
        """Return the symbols within depth steps, nearest first and then by id.

        Unresolved edges, and edges to a symbol that is not stored, are not followed. An unknown
        symbol has no neighbours.

        Args:
            namespace: Where to search.
            symbol_id: Where to start. It is never in the result.
            edge_types: The edges to follow.
            depth: The most steps to take.
            direction: "in" follows the edges backwards, from a function to its callers.

        Raises:
            IndexNotFound: If the namespace was never written, or was dropped.
            ValueError: If depth is below 1.
        """

    def edges(self, namespace: Namespace, path: str) -> list[Edge]:
        """Return the edges that leave the symbols of one file, unresolved ones included.

        Raises:
            IndexNotFound: If the namespace was never written, or was dropped.
        """

    def delete(self, namespace: Namespace, path: str) -> None:
        """Remove the symbols of one file and the edges that leave them."""

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""
