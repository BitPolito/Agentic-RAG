"""Behaviour every `CodeGraphStore` must have (ADR-0008).

Subclass the class and override its fixture and nothing else:

    class TestSqliteCodeGraphStore(CodeGraphStoreConformance):
        @pytest.fixture
        def store(self, tmp_path: Path) -> CodeGraphStore:
            return SqliteCodeGraphStore(tmp_path / "graph.db")
"""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from itertools import pairwise
from typing import Any, Literal

import pytest
from agentic_rag.errors import IndexNotFound
from agentic_rag.testing.conformance import NAMESPACE, OTHER_NAMESPACE, THREADS, in_threads

from agentic_rag_code.ports import CodeGraphStore
from agentic_rag_code.types import Edge, EdgeType, Symbol, SymbolKind

# Paths that collide when an adapter matches them by pattern or builds a query without escaping.
A = "pkg/a_b.py"
B = "pkg/aXb.py"
C = "it's %/è 鍵.py"

CALLS = EdgeType.CALLS
IMPORTS = EdgeType.IMPORTS


def make_symbol(path: str, name: str = "f", line: int = 1) -> Symbol:
    """Build a function of the repository `repo`."""
    return Symbol(f"repo:{path}::{name}", SymbolKind.FUNCTION, path, name, line, line + 2)


def make_edge(
    source: Symbol, target: Symbol | str, type_: EdgeType = CALLS, *, unresolved: bool = False
) -> Edge:
    """Build an edge that starts from the first line of its source."""
    name = target if isinstance(target, str) else target.id
    return Edge(source.id, type_, name, source.line_start, unresolved)


def write_chain(store: CodeGraphStore, length: int) -> list[Symbol]:
    """Store functions that call the next one. The names do not follow the order of the calls."""
    chain = [make_symbol(A, f"f{length - number}") for number in range(length)]
    edges = [make_edge(source, target) for source, target in pairwise(chain)]
    store.replace(NAMESPACE, A, chain, edges)
    return chain


class CodeGraphStoreConformance:
    """Rules of `CodeGraphStore`."""

    a = make_symbol(A)
    b = make_symbol(B)
    c = make_symbol(C)

    @pytest.fixture
    def store(self) -> CodeGraphStore:
        """Return an empty store."""
        raise NotImplementedError

    def near(
        self,
        store: CodeGraphStore,
        start: Symbol,
        types: AbstractSet[EdgeType] = frozenset({CALLS}),
        depth: int = 1,
        direction: Literal["out", "in"] = "out",
    ) -> list[Symbol]:
        """Return the neighbours in the first namespace."""
        return store.neighbors(NAMESPACE, start.id, types, depth, direction=direction)

    def assert_no_namespace(self, store: CodeGraphStore, namespace: str = NAMESPACE) -> None:
        """Check that both reads raise IndexNotFound."""
        with pytest.raises(IndexNotFound) as caught:
            store.neighbors(namespace, self.a.id, {CALLS})
        assert caught.value.backend
        with pytest.raises(IndexNotFound):
            store.edges(namespace, A)

    def write_a_calls_b(self, store: CodeGraphStore, namespace: str = NAMESPACE) -> None:
        """Store two files, with a call from the first to the second."""
        store.replace(namespace, A, [self.a], [make_edge(self.a, self.b)])
        store.replace(namespace, B, [self.b], [])

    def test_it_has_the_methods_of_the_port(self, store: CodeGraphStore) -> None:
        assert isinstance(store, CodeGraphStore)

    def test_symbols_and_edges_come_back_as_they_were_written(self, store: CodeGraphStore) -> None:
        symbols = [
            Symbol(f"repo:{C}::{kind}", kind, C, f"Outer.<locals>.{kind}#1", number, number * 10)
            for number, kind in enumerate(SymbolKind, start=1)
        ]
        edges = [
            Edge(symbols[0].id, type_, target.id, number)
            for number, (type_, target) in enumerate(
                [(type_, target) for type_ in EdgeType for target in symbols[1:]], start=1
            )
        ]
        unresolved = Edge(symbols[1].id, CALLS, 'it\'s "x"[].get', 99, unresolved=True)
        store.replace(NAMESPACE, C, symbols, [*edges, unresolved])

        assert set(store.edges(NAMESPACE, C)) == {*edges, unresolved}
        assert len(store.edges(NAMESPACE, C)) == len(edges) + 1
        for type_ in EdgeType:
            found = self.near(store, symbols[0], {type_})
            assert found == sorted(symbols[1:], key=lambda symbol: symbol.id)

    def test_replace_leaves_nothing_of_the_old_version(self, store: CodeGraphStore) -> None:
        old = make_symbol(A, "old")
        store.replace(
            NAMESPACE, A, [self.a, old], [make_edge(self.a, self.b), make_edge(old, self.b)]
        )
        store.replace(NAMESPACE, B, [self.b], [])
        moved = make_symbol(A, line=7)
        store.replace(NAMESPACE, A, [moved], [make_edge(moved, "print", unresolved=True)])

        assert store.edges(NAMESPACE, A) == [make_edge(moved, "print", unresolved=True)]
        assert self.near(store, self.b, direction="in") == []
        store.replace(NAMESPACE, B, [self.b], [make_edge(self.b, self.a), make_edge(self.b, old)])
        assert self.near(store, self.b) == [moved]

    def test_replace_keeps_the_other_files(self, store: CodeGraphStore) -> None:
        self.write_a_calls_b(store)
        store.replace(NAMESPACE, C, [self.c], [make_edge(self.c, self.b)])
        store.replace(NAMESPACE, C, [], [])
        assert store.edges(NAMESPACE, A) == [make_edge(self.a, self.b)]
        assert self.near(store, self.a) == [self.b]

    def test_replace_can_be_repeated(self, store: CodeGraphStore) -> None:
        for _ in range(2):
            self.write_a_calls_b(store)
        assert store.edges(NAMESPACE, A) == [make_edge(self.a, self.b)]
        assert self.near(store, self.a) == [self.b]

    @pytest.mark.parametrize(
        ("symbols", "edges"),
        [
            ([make_symbol(A, "new"), make_symbol(B, "new")], []),
            ([make_symbol(A, "new"), make_symbol(A, "new", line=9)], []),
            ([make_symbol(A, "new")], [make_edge(make_symbol(B), "print", unresolved=True)]),
        ],
        ids=["symbol of another path", "repeated id", "edge from another file"],
    )
    def test_replace_rejects_a_wrong_file_and_keeps_the_old_one(
        self, store: CodeGraphStore, symbols: Sequence[Symbol], edges: Sequence[Edge]
    ) -> None:
        self.write_a_calls_b(store)
        with pytest.raises(ValueError):
            store.replace(NAMESPACE, A, symbols, edges)
        assert store.edges(NAMESPACE, A) == [make_edge(self.a, self.b)]
        assert self.near(store, self.a) == [self.b]

    def test_a_rejected_file_does_not_create_the_namespace(self, store: CodeGraphStore) -> None:
        with pytest.raises(ValueError):
            store.replace(NAMESPACE, A, [self.b], [])
        self.assert_no_namespace(store)

    def test_files_can_be_written_in_any_order(self, store: CodeGraphStore) -> None:
        store.replace(NAMESPACE, A, [self.a], [make_edge(self.a, self.b)])
        assert self.near(store, self.a) == []
        store.replace(NAMESPACE, B, [self.b], [])
        assert self.near(store, self.a) == [self.b]

    def test_edges_to_a_deleted_file_work_again_when_it_returns(
        self, store: CodeGraphStore
    ) -> None:
        self.write_a_calls_b(store)
        for _ in range(2):
            store.delete(NAMESPACE, B)
            assert store.edges(NAMESPACE, A) == [make_edge(self.a, self.b)]
            assert self.near(store, self.a) == []
            # The caller is there, but the symbol it calls is unknown.
            assert self.near(store, self.b, direction="in") == []
        store.replace(NAMESPACE, B, [self.b], [])
        assert self.near(store, self.a) == [self.b]
        assert self.near(store, self.b, direction="in") == [self.a]

    def test_delete_removes_the_symbols_and_their_outgoing_edges(
        self, store: CodeGraphStore
    ) -> None:
        self.write_a_calls_b(store)
        for _ in range(2):
            store.delete(NAMESPACE, A)
            assert store.edges(NAMESPACE, A) == []
            assert self.near(store, self.b, direction="in") == []

    def test_the_namespace_stays_when_its_last_file_is_deleted(self, store: CodeGraphStore) -> None:
        store.replace(NAMESPACE, A, [self.a], [])
        store.delete(NAMESPACE, A)
        assert self.near(store, self.a) == []

    def test_delete_and_drop_of_an_absent_namespace_do_nothing(self, store: CodeGraphStore) -> None:
        self.assert_no_namespace(store)
        store.delete(NAMESPACE, A)
        store.drop(NAMESPACE)
        self.assert_no_namespace(store)

    def test_drop_removes_the_namespace_and_can_be_repeated(self, store: CodeGraphStore) -> None:
        self.write_a_calls_b(store)
        for _ in range(2):
            store.drop(NAMESPACE)
            self.assert_no_namespace(store)
        store.replace(NAMESPACE, B, [self.b], [make_edge(self.b, self.a)])
        assert store.edges(NAMESPACE, A) == []
        assert self.near(store, self.b) == []
        assert self.near(store, self.b, direction="in") == []

    def test_a_namespace_never_shows_the_content_of_another(self, store: CodeGraphStore) -> None:
        edges = [make_edge(self.a, self.b), make_edge(self.a, self.c)]
        store.replace(NAMESPACE, A, [self.a], edges)
        store.replace(NAMESPACE, B, [self.b], [])
        self.assert_no_namespace(store, OTHER_NAMESPACE)

        # The same ids in both, with other calls. Only the second has c.
        store.replace(OTHER_NAMESPACE, A, [self.a], [make_edge(self.a, self.c)])
        store.replace(OTHER_NAMESPACE, C, [self.c], [make_edge(self.c, self.b)])
        store.replace(OTHER_NAMESPACE, B, [self.b], [make_edge(self.b, self.a)])
        assert self.near(store, self.a, depth=9) == [self.b]
        assert self.near(store, self.b, depth=9, direction="in") == [self.a]
        assert self.near(store, self.a, depth=9, direction="in") == []
        assert store.neighbors(OTHER_NAMESPACE, self.a.id, {CALLS}, 9) == [self.c, self.b]
        assert set(store.edges(NAMESPACE, A)) == set(edges)

        store.delete(OTHER_NAMESPACE, A)
        assert self.near(store, self.a) == [self.b]
        store.drop(OTHER_NAMESPACE)
        assert self.near(store, self.a) == [self.b]
        assert set(store.edges(NAMESPACE, A)) == set(edges)

    def test_unknown_symbols_and_files_give_an_empty_result(self, store: CodeGraphStore) -> None:
        self.write_a_calls_b(store)
        assert store.edges(NAMESPACE, "absent.py") == []
        for pattern in ("repo:absent.py::f", "%", ""):
            assert store.neighbors(NAMESPACE, pattern, {CALLS}, 3) == []

    def test_similar_ids_are_different_symbols(self, store: CodeGraphStore) -> None:
        store.replace(NAMESPACE, A, [self.a], [])
        store.replace(NAMESPACE, B, [self.b], [make_edge(self.b, self.c)])
        store.replace(NAMESPACE, C, [self.c], [make_edge(self.c, self.b)])
        assert self.near(store, self.a) == []
        assert self.near(store, self.a, direction="in") == []

    def test_unresolved_edges_are_kept_and_never_followed(self, store: CodeGraphStore) -> None:
        # The name as written is equal to the id of a symbol.
        edge = make_edge(self.a, self.b, unresolved=True)
        store.replace(NAMESPACE, A, [self.a], [edge])
        store.replace(NAMESPACE, B, [self.b], [])
        assert store.edges(NAMESPACE, A) == [edge]
        assert self.near(store, self.a) == []
        assert self.near(store, self.b, direction="in") == []

    def test_only_the_given_edge_types_are_followed(self, store: CodeGraphStore) -> None:
        store.replace(
            NAMESPACE, A, [self.a], [make_edge(self.a, self.b), make_edge(self.a, self.c, IMPORTS)]
        )
        store.replace(NAMESPACE, B, [self.b], [])
        store.replace(NAMESPACE, C, [self.c], [])
        assert self.near(store, self.a, {CALLS}) == [self.b]
        assert self.near(store, self.a, {IMPORTS}) == [self.c]
        assert {s.id for s in self.near(store, self.a, {CALLS, IMPORTS})} == {self.b.id, self.c.id}
        assert self.near(store, self.a, set()) == []

    @pytest.mark.parametrize("depth", [1, 2, 3, 100])
    def test_neighbors_are_the_nearest_first(self, store: CodeGraphStore, depth: int) -> None:
        chain = write_chain(store, 5)
        assert self.near(store, chain[0], depth=depth) == chain[1:][:depth]
        backwards = chain[::-1]
        assert self.near(store, chain[-1], depth=depth, direction="in") == backwards[1:][:depth]

    def test_symbols_at_the_same_distance_go_by_id(self, store: CodeGraphStore) -> None:
        start, *others = [make_symbol(A, name) for name in ("start", "z", "a", "é", "Z", "m")]
        store.replace(NAMESPACE, A, [start, *others], [make_edge(start, s) for s in others])
        assert self.near(store, start) == sorted(others, key=lambda symbol: symbol.id)

    def test_a_symbol_reached_twice_is_returned_once_at_its_shortest_distance(
        self, store: CodeGraphStore
    ) -> None:
        start, left, right, end = [make_symbol(A, name) for name in ("s", "y", "z", "a")]
        pairs = [(start, left), (start, right), (start, right), (left, end), (right, end)]
        pairs.append((left, right))
        store.replace(
            NAMESPACE, A, [start, left, right, end], [make_edge(one, two) for one, two in pairs]
        )
        assert self.near(store, start, depth=3) == [left, right, end]

    def test_a_cycle_ends_and_never_returns_the_start(self, store: CodeGraphStore) -> None:
        one, two, three = [make_symbol(A, name) for name in ("one", "two", "three")]
        pairs = [(one, one), (one, two), (two, one), (two, three), (three, two), (three, one)]
        store.replace(NAMESPACE, A, [one, two, three], [make_edge(s, t) for s, t in pairs])
        assert self.near(store, one, depth=10**9) == [two, three]
        assert self.near(store, one, depth=10**9, direction="in") == [three, two]

    def test_a_very_deep_graph_is_followed_to_its_end(self, store: CodeGraphStore) -> None:
        chain = write_chain(store, 3000)
        assert self.near(store, chain[0], depth=10**9) == chain[1:]

    @pytest.mark.parametrize("depth", [0, -1])
    def test_depth_below_one_is_rejected(self, store: CodeGraphStore, depth: int) -> None:
        self.write_a_calls_b(store)
        with pytest.raises(ValueError):
            self.near(store, self.a, depth=depth)

    def test_an_unknown_direction_is_rejected(self, store: CodeGraphStore) -> None:
        self.write_a_calls_b(store)
        direction: Any = "both"
        with pytest.raises(ValueError):
            self.near(store, self.a, direction=direction)

    def test_threads_never_see_a_part_of_a_file(self, store: CodeGraphStore) -> None:
        def version(number: int) -> tuple[list[Symbol], list[Edge]]:
            symbols = [make_symbol(A, f"v{number}_{index}") for index in range(20)]
            return symbols, [make_edge(symbol, f"v{number}", unresolved=True) for symbol in symbols]

        store.replace(NAMESPACE, A, *version(0))

        def work(number: int) -> None:
            own = make_symbol(f"file{number}.py")
            store.replace(NAMESPACE, own.path, [own], [make_edge(own, self.b)])
            for _ in range(5):
                store.replace(NAMESPACE, A, *version(number))
                edges = store.edges(NAMESPACE, A)
                assert len(edges) == 20
                assert len({edge.target for edge in edges}) == 1

        in_threads([lambda n=n: work(n) for n in range(THREADS)])
        store.replace(NAMESPACE, B, [self.b], [])
        assert len(self.near(store, self.b, direction="in")) == THREADS
