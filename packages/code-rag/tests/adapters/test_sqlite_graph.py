import sqlite3
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from agentic_rag.errors import AgenticRagError, BackendUnavailable, IndexNotFound
from agentic_rag.testing.conformance import NAMESPACE
from agentic_rag_code.adapters.sqlite import SqliteCodeGraphStore
from agentic_rag_code.ports import CodeGraphStore
from agentic_rag_code.testing.conformance import (
    CALLS,
    A,
    B,
    CodeGraphStoreConformance,
    make_edge,
    make_symbol,
)
from agentic_rag_code.types import Symbol, SymbolKind


class TestSqliteCodeGraphStore(CodeGraphStoreConformance):
    @pytest.fixture
    def store(self, tmp_path: Path) -> CodeGraphStore:
        return SqliteCodeGraphStore(tmp_path / "absent" / "graph.db")


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "graph.db"


def calls(path: Path) -> list[Callable[[], object]]:
    """Return one call of each method."""
    store = SqliteCodeGraphStore(path, timeout=0.05)
    return [
        lambda: store.replace(NAMESPACE, A, [make_symbol(A)], []),
        lambda: store.neighbors(NAMESPACE, make_symbol(A).id, {CALLS}),
        lambda: store.edges(NAMESPACE, A),
        lambda: store.delete(NAMESPACE, A),
        lambda: store.drop(NAMESPACE),
    ]


def assert_all_fail(path: Path, error: type[AgenticRagError]) -> None:
    for call in calls(path):
        with pytest.raises(AgenticRagError) as caught:
            call()
        assert type(caught.value) is error
        assert caught.value.backend == "sqlite"


def test_the_graph_is_there_after_a_restart(path: Path) -> None:
    edge = make_edge(make_symbol(A), "print", unresolved=True)
    SqliteCodeGraphStore(path).replace(NAMESPACE, A, [make_symbol(A)], [edge])
    assert SqliteCodeGraphStore(path).edges(NAMESPACE, A) == [edge]


def test_a_write_that_fails_halfway_leaves_the_old_version(path: Path) -> None:
    store = SqliteCodeGraphStore(path)
    old = make_symbol(A, "old")
    store.replace(NAMESPACE, A, [old], [make_edge(old, make_symbol(B))])
    store.replace(NAMESPACE, B, [make_symbol(B)], [])
    # The second symbol has the id of a symbol in the other file.
    stolen = Symbol(make_symbol(B).id, SymbolKind.FUNCTION, A, "f", 1, 1)
    with pytest.raises(AgenticRagError) as caught:
        store.replace(NAMESPACE, A, [make_symbol(A), stolen], [])
    assert not isinstance(caught.value, BackendUnavailable)
    assert store.neighbors(NAMESPACE, old.id, {CALLS}) == [make_symbol(B)]


def test_reading_does_not_create_the_file(path: Path) -> None:
    with pytest.raises(IndexNotFound):
        SqliteCodeGraphStore(path).edges(NAMESPACE, A)
    assert not path.exists()


def test_the_database_of_another_program_is_refused_and_left_as_it_was(path: Path) -> None:
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE edges (name TEXT)")
        db.execute("INSERT INTO edges VALUES ('mine')")
    db.close()
    before = path.read_bytes()
    assert_all_fail(path, AgenticRagError)
    assert path.read_bytes() == before


def test_a_file_that_is_not_a_database_is_refused_and_left_as_it_was(path: Path) -> None:
    path.write_text("notes about the graph\n" * 100)
    before = path.read_bytes()
    assert_all_fail(path, AgenticRagError)
    assert path.read_bytes() == before


def test_a_damaged_graph_is_an_error_and_not_an_outage(path: Path) -> None:
    store = SqliteCodeGraphStore(path)
    symbols = [make_symbol(A, f"f{number}") for number in range(500)]
    store.replace(NAMESPACE, A, symbols, [make_edge(symbol, symbols[0]) for symbol in symbols])
    data = path.read_bytes()
    # The header stays good, so the file still looks like a graph.
    path.write_bytes(data[:4096] + b"\xff" * (len(data) - 4096))
    assert_all_fail(path, AgenticRagError)


def test_a_graph_without_its_tables_is_an_error_and_not_an_outage(path: Path) -> None:
    calls(path)[0]()
    db = sqlite3.connect(path)
    db.execute("DROP TABLE edges")
    db.close()
    for call in calls(path)[:4]:
        with pytest.raises(AgenticRagError, match="no such table") as caught:
            call()
        assert not isinstance(caught.value, BackendUnavailable)


def test_a_relative_path_survives_a_change_of_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = SqliteCodeGraphStore(Path("graph.db"))
    store.replace(NAMESPACE, A, [make_symbol(A)], [])
    monkeypatch.chdir("/")
    assert store.edges(NAMESPACE, A) == []


def test_a_file_that_cannot_be_opened_is_an_outage(tmp_path: Path) -> None:
    assert_all_fail(tmp_path, BackendUnavailable)
    (tmp_path / "file").write_text("")
    with pytest.raises(BackendUnavailable):
        SqliteCodeGraphStore(tmp_path / "file" / "graph.db").drop(NAMESPACE)


def test_a_lock_held_for_too_long_is_an_outage(path: Path) -> None:
    calls(path)[0]()
    other = sqlite3.connect(path, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    assert_all_fail(path, BackendUnavailable)
    other.close()
    calls(path)[0]()


WRITER = """
import sys
from pathlib import Path
from agentic_rag_code.adapters.sqlite import SqliteCodeGraphStore
from agentic_rag_code.testing.conformance import make_edge, make_symbol

store = SqliteCodeGraphStore(Path(sys.argv[1]), timeout=60)
print("ready", flush=True)
sys.stdin.readline()
for number in range(30):
    symbol = make_symbol(f"{sys.argv[2]}{number}.py")
    store.replace("shared", symbol.path, [symbol], [make_edge(symbol, make_symbol("hub.py"))])
    assert store.edges("shared", symbol.path)
"""


def test_two_processes_can_create_and_write_the_same_graph(path: Path) -> None:
    writers = [
        subprocess.Popen(
            [sys.executable, "-c", WRITER, str(path), name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for name in ("one", "two")
    ]
    for writer in writers:
        assert writer.stdout and writer.stdout.readline() == "ready\n"
    # Both start now, so that they also race to create the tables.
    for writer in writers:
        assert writer.stdin
        writer.stdin.write("\n")
        writer.stdin.flush()
    for writer in writers:
        writer.communicate(timeout=60)
    assert [writer.returncode for writer in writers] == [0, 0]

    store = SqliteCodeGraphStore(path)
    hub = make_symbol("hub.py")
    store.replace("shared", hub.path, [hub], [])
    assert len(store.neighbors("shared", hub.id, {CALLS}, direction="in")) == 60
