import math
import random
import signal
import sqlite3
import subprocess
import sys
import threading
import traceback
import tracemalloc
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from agentic_rag.adapters.memory import InMemoryVectorStore
from agentic_rag.adapters.vector.sqlite import SqliteVectorStore
from agentic_rag.errors import AgenticRagError, BackendUnavailable, IndexNotFound
from agentic_rag.ports import VectorStore
from agentic_rag.testing.conformance import (
    DOC,
    NAMESPACE,
    OTHER_DOC,
    VectorStoreConformance,
    in_threads,
    make_chunk,
)
from agentic_rag.types import Chunk, ScoredChunk, Vector

X, Y = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]


class Reopened:
    """Opens the store again for every call, as after a restart."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def replace(
        self, namespace: str, doc_id: str, chunks: Sequence[Chunk], vectors: Sequence[Vector]
    ) -> None:
        SqliteVectorStore(self.path).replace(namespace, doc_id, chunks, vectors)

    def search(
        self, namespace: str, vector: Vector, k: int, *, doc_ids: AbstractSet[str] | None = None
    ) -> list[ScoredChunk]:
        return SqliteVectorStore(self.path).search(namespace, vector, k, doc_ids=doc_ids)

    def delete(self, namespace: str, doc_id: str) -> None:
        SqliteVectorStore(self.path).delete(namespace, doc_id)

    def drop(self, namespace: str) -> None:
        SqliteVectorStore(self.path).drop(namespace)


class TestSqliteVectorStore(VectorStoreConformance):
    @pytest.fixture(params=[SqliteVectorStore, Reopened])
    def store(self, request: pytest.FixtureRequest, tmp_path: Path) -> VectorStore:
        store: VectorStore = request.param(tmp_path / "absent" / "vectors.db")
        return store


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "vectors.db"


def write(store: VectorStore, vectors: dict[str, Vector], doc_id: str = DOC) -> None:
    chunks = [make_chunk(name, doc_id=doc_id) for name in vectors]
    store.replace(NAMESPACE, doc_id, chunks, list(vectors.values()))


def found(store: VectorStore, vector: Vector = X, k: int = 10) -> list[tuple[str, float]]:
    return [(hit.chunk.id, round(hit.score, 4)) for hit in store.search(NAMESPACE, vector, k)]


def calls(path: Path) -> list[Callable[[], object]]:
    """Return one call of each method."""
    store = SqliteVectorStore(path, timeout=0.05)
    return [
        lambda: write(store, {"c1": X}),
        lambda: store.search(NAMESPACE, X, 1),
        lambda: store.delete(NAMESPACE, DOC),
        lambda: store.drop(NAMESPACE),
    ]


def assert_all_fail(path: Path, error: type[AgenticRagError]) -> None:
    for call in calls(path):
        with pytest.raises(AgenticRagError) as caught:
            call()
        assert type(caught.value) is error
        assert caught.value.backend == "sqlite"


# Same results as the store in memory


def test_order_ties_and_filters_are_those_of_the_store_in_memory(path: Path) -> None:
    rng = random.Random(7)
    dimension = 67  # not a multiple of what a processor multiplies at once
    # Few different vectors, so most chunks tie with others, in and across documents.
    vectors = [[rng.gauss(0, 1) for _ in range(dimension)] for _ in range(12)]
    vectors.append([0.0] * dimension)
    memory, saved = InMemoryVectorStore(), SqliteVectorStore(path)
    docs = [f"doc-{number}" for number in range(30)]
    ids = [f"c{number:03}" for number in range(900)]
    for step in range(60):
        doc_id = rng.choice(docs)
        names = rng.sample(ids, rng.randrange(25))
        document = {f"{name} of {doc_id}": rng.choice(vectors) for name in names}
        for store in (memory, saved):
            write(store, document, doc_id)
            if step % 7 == 6:
                store.delete(NAMESPACE, docs[step % 30])
        query = [rng.gauss(0, 1) for _ in range(dimension)]
        for doc_ids in (None, set(rng.sample(docs, 2)), set(docs[:25]), {"absent"}, set[str]()):
            for k in (0, 1, 7, 50, 10_000):
                expected = memory.search(NAMESPACE, query, k, doc_ids=doc_ids)
                hits = saved.search(NAMESPACE, query, k, doc_ids=doc_ids)
                assert [hit.chunk for hit in hits] == [hit.chunk for hit in expected]
                assert [hit.score for hit in hits] == pytest.approx(
                    [hit.score for hit in expected], abs=1e-6
                )


@pytest.mark.parametrize("store_type", [InMemoryVectorStore, SqliteVectorStore])
def test_a_vector_of_length_zero_is_similar_to_nothing(
    store_type: type[VectorStore], path: Path
) -> None:
    store = store_type(path) if store_type is SqliteVectorStore else store_type()
    write(store, {"zero": [0.0] * 3, "opposite": [-1.0, 0.0, 0.0], "same": X})
    assert found(store) == [("same", 1.0), ("zero", 0.0), ("opposite", -1.0)]
    assert found(store, [0.0] * 3) == [("opposite", 0.0), ("same", 0.0), ("zero", 0.0)]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_vector_that_is_not_finite_scores_nan_as_in_memory(path: Path, value: float) -> None:
    memory, saved = InMemoryVectorStore(), SqliteVectorStore(path)
    for store in (memory, saved):
        write(store, {"bad": [value, 1.0, 0.0], "far": Y, "same": X})
        scores = {hit.chunk.id: hit.score for hit in store.search(NAMESPACE, X, 3)}
        assert math.isnan(scores.pop("bad"))
        assert scores == pytest.approx({"same": 1.0, "far": 0.0})
        assert all(math.isnan(hit.score) for hit in store.search(NAMESPACE, [value, 0.0, 0.0], 3))
    # The store in memory gives no order here. This one never lets it hide a good chunk.
    assert [name for name, _ in found(saved)] == ["same", "far", "bad"]
    assert [name for name, _ in found(saved, k=2)] == ["same", "far"]


def test_a_namespace_keeps_its_dimensions_until_it_is_dropped(path: Path) -> None:
    store = SqliteVectorStore(path)
    write(store, {})
    assert store.search(NAMESPACE, [1.0], 5) == []  # as in memory: nothing to compare
    write(store, {"c1": X})
    for vectors in ({"c2": [1.0, 0.0]}, {"c2": X, "c3": [1.0]}):
        for doc_id in (DOC, OTHER_DOC):
            with pytest.raises(ValueError, match="dimensions"):
                write(store, vectors, doc_id)
    assert found(store) == [("c1", 1.0)]
    store.drop(NAMESPACE)
    write(store, {"c2": [1.0, 0.0]})
    assert found(store, [1.0, 0.0]) == [("c2", 1.0)]


# Threads, processes and crashes


COMMANDS = """
import sys
from pathlib import Path
from agentic_rag.adapters.vector.sqlite import SqliteVectorStore
from agentic_rag.errors import IndexNotFound
from agentic_rag.testing.conformance import NAMESPACE, make_chunk

store = SqliteVectorStore(Path(sys.argv[1]))
for line in sys.stdin:
    command, *names = line.split()
    if command == "replace":
        chunks = [make_chunk(name, doc_id=names[0]) for name in names[1:]]
        store.replace(NAMESPACE, names[0], chunks, [[1.0, 0.0, 0.0]] * len(chunks))
    elif command == "delete":
        store.delete(NAMESPACE, names[0])
    elif command == "drop":
        store.drop(NAMESPACE)
    try:
        print(*[hit.chunk.id for hit in store.search(NAMESPACE, [1.0, 0.0, 0.0], 10)], flush=True)
    except IndexNotFound:
        print("absent", flush=True)
"""


def test_two_processes_see_what_the_other_writes(path: Path) -> None:
    store = SqliteVectorStore(path)

    def here() -> str:
        try:
            return " ".join(name for name, _ in found(store))
        except IndexNotFound:
            return "absent"

    with subprocess.Popen(
        [sys.executable, "-c", COMMANDS, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as other:
        assert other.stdin and other.stdout

        def there(command: str = "search") -> str:
            assert other.stdin and other.stdout
            print(command, file=other.stdin, flush=True)
            return other.stdout.readline().strip()

        # Written there, seen here.
        for command, expected in [
            ("replace a a1 a2", "a1 a2"),
            ("replace b b1", "a1 a2 b1"),
            ("replace a a3", "a3 b1"),
            ("delete b", "a3"),
            ("drop", "absent"),
        ]:
            assert there(command) == expected
            assert here() == expected

        # Written here, seen there.
        write(store, {"a1": X, "a2": X}, "a")
        assert there() == here() == "a1 a2"
        write(store, {"a3": X}, "a")
        assert there() == here() == "a3"
        store.delete(NAMESPACE, "a")
        assert there() == here() == ""
        write(store, {"a4": X}, "a")
        assert there() == here() == "a4"

        # Dropped and written again, with the same number of writes as before.
        store.drop(NAMESPACE)
        for name in ("b1", "b2", "b3"):
            write(store, {name: X}, "a")
        store.delete(NAMESPACE, "absent")
        assert there() == here() == "b3"
        there("drop")
        for name in ("c1", "c2", "c3"):
            there(f"replace a {name}")
        assert there("delete absent") == here() == "c3"

        # The file itself is deleted, so that every number in it starts again.
        path.unlink()
        for name in ("d1", "d2", "d3"):
            write(store, {name: Y}, "a")
        store.delete(NAMESPACE, "absent")
        assert there() == "d3"
        assert found(store, Y) == [("d3", 1.0)]


def test_rows_are_read_once_by_all_threads_and_again_only_if_they_change(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteVectorStore(path)
    write(store, {f"a{number}": X for number in range(500)}, "a")
    read: list[object] = []
    real = np.frombuffer

    def count(*args: Any) -> object:
        read.append(args)
        return real(*args)

    monkeypatch.setattr(np, "frombuffer", count)
    start = threading.Barrier(4)

    def search() -> int:
        start.wait()
        return len(found(store, k=1000))

    assert in_threads([search] * 4) == [500] * 4
    assert len(read) == 500
    write(store, {"b1": X}, "b")
    assert len(found(store, k=1000)) == 501
    assert len(read) == 501


WRITER = """
import sys
from pathlib import Path
from agentic_rag.adapters.vector.sqlite import SqliteVectorStore
from agentic_rag.testing.conformance import NAMESPACE, make_chunk

store = SqliteVectorStore(Path(sys.argv[1]), timeout=60)
print("ready", flush=True)
sys.stdin.readline()
for number in range(20):
    doc_id = f"{sys.argv[2]}{number}"
    store.replace(NAMESPACE, doc_id, [make_chunk(doc_id, doc_id=doc_id)], [[1.0, 0.0, 0.0]])
    hits = store.search(NAMESPACE, [1.0, 0.0, 0.0], 100)
    assert doc_id in [hit.chunk.id for hit in hits]
"""


def test_two_processes_can_create_and_write_the_same_file(path: Path) -> None:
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
    assert len(found(SqliteVectorStore(path), k=100)) == 40


def test_searches_never_see_half_of_a_change(path: Path) -> None:
    store = SqliteVectorStore(path, timeout=60)
    # Each version has its own size, direction and text, and moves lines of the matrix.
    versions = {"even": ([1.0] + [0.0] * 63, 40), "odd": ([0.0, 1.0] + [0.0] * 62, 90)}
    query = [0.6, 0.8] + [0.0] * 62
    expected = {("even", 40, 0.6), ("odd", 90, 0.8)}

    def replace(doc_id: str, text: str) -> None:
        vector, size = versions[text]
        chunks = [make_chunk(f"{doc_id} {n}", text, doc_id=doc_id) for n in range(size)]
        store.replace(NAMESPACE, doc_id, chunks, [vector] * size)

    for doc_id in ("a", "b"):
        replace(doc_id, "even")
    done = threading.Event()

    def change(doc_id: str) -> None:
        for number in range(60):
            replace(doc_id, "odd" if number % 2 == 0 else "even")

    def look() -> int:
        count = 0
        while not done.is_set():
            hits = store.search(NAMESPACE, query, 1000)
            for doc_id in ("a", "b"):
                mine = [hit for hit in hits if hit.chunk.doc_id == doc_id]
                seen = {(hit.chunk.text, len(mine), round(hit.score, 4)) for hit in mine}
                assert len(seen) == 1 and seen <= expected
            count += 1
        return count

    def change_both() -> int:
        try:
            in_threads([lambda: change("a"), lambda: change("b")])
        finally:
            done.set()
        return 1

    assert all(in_threads([change_both, look, look, look]))


KILLED = """
import os, signal, sqlite3, sys
from pathlib import Path
from agentic_rag.adapters.vector.sqlite import SqliteVectorStore
from agentic_rag.testing.conformance import DOC, NAMESPACE, make_chunk

class Killed(sqlite3.Connection):
    def execute(self, statement, *args):
        if statement == "COMMIT":
            if sys.argv[2] == "after":
                super().execute(statement)
            os.kill(os.getpid(), signal.SIGKILL)
        return super().execute(statement, *args)

connect = sqlite3.connect
sqlite3.connect = lambda *args, **options: connect(*args, factory=Killed, **options)
chunks = [make_chunk(f"new {number}") for number in range(1000)]
SqliteVectorStore(Path(sys.argv[1])).replace(NAMESPACE, DOC, chunks, [[0.0, 1.0] * 512] * 1000)
"""


@pytest.mark.parametrize(
    ("moment", "version", "size"), [("before", "old", 700), ("after", "new", 1000)]
)
def test_a_killed_replace_leaves_the_old_version_or_the_new_one(
    path: Path, moment: str, version: str, size: int
) -> None:
    store = SqliteVectorStore(path)
    write(store, {f"old {number}": [1.0, 0.0] * 512 for number in range(700)})
    assert len(found(store, [1.0, 0.0] * 512, 2000)) == 700
    before = path.read_bytes()
    done = subprocess.run([sys.executable, "-c", KILLED, str(path), moment], check=False)
    assert done.returncode == -signal.SIGKILL
    # The document is larger than the memory of SQLite, so a part of it was in the file.
    assert path.read_bytes() != before

    direction = [1.0, 0.0] if version == "old" else [0.0, 1.0]
    for reader in (store, SqliteVectorStore(path)):
        hits = found(reader, direction * 512, 2000)
        assert sorted(hits) == sorted((f"{version} {number}", 1.0) for number in range(size))
    write(store, {"next": [1.0, 0.0] * 512})
    assert found(store, [1.0, 0.0] * 512) == [("next", 1.0)]


def test_a_search_that_fails_while_it_loads_leaves_nothing_behind(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteVectorStore(path)
    write(store, {"a1": X, "a2": X}, "a")
    found(store)
    write(store, {"b1": Y, "b2": Y, "b3": Y}, "b")
    real, count = np.frombuffer, 0

    def fail(*args: Any) -> object:
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("disk I/O error")
        return real(*args)

    monkeypatch.setattr(np, "frombuffer", fail)
    with pytest.raises(BackendUnavailable, match="disk"):
        found(store)
    names = [("b1", 1.0), ("b2", 1.0), ("b3", 1.0), ("a1", 0.0), ("a2", 0.0)]
    assert found(store, Y) == names


def test_memory_holds_one_copy_of_the_vectors(path: Path) -> None:
    store = SqliteVectorStore(path)
    size, dimension, documents = 40, 256, 50
    vectors = [[1.0] * dimension] * size

    def replace(number: int) -> None:
        doc_id = f"doc-{number}"
        chunks = [make_chunk(f"{doc_id} {n}", doc_id=doc_id) for n in range(size)]
        store.replace(NAMESPACE, doc_id, chunks, vectors)

    for number in range(documents):
        replace(number)
    tracemalloc.start()
    try:
        for number in range(documents):
            store.search(NAMESPACE, vectors[0], 5)
            replace(number)
        store.search(NAMESPACE, vectors[0], 5)
        used, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert used < 1.2 * size * documents * dimension * 4


# Errors


def test_reading_does_not_create_the_file(path: Path) -> None:
    with pytest.raises(IndexNotFound):
        found(SqliteVectorStore(path))
    assert not path.exists()


def test_a_write_that_fails_halfway_leaves_the_old_version(path: Path) -> None:
    store = SqliteVectorStore(path)
    write(store, {"old": X})
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TRIGGER refuse BEFORE INSERT ON chunks WHEN NEW.chunk LIKE '%bad%'"
            " BEGIN SELECT RAISE(ABORT, 'refused'); END"
        )
    db.close()
    with pytest.raises(AgenticRagError, match="refused"):
        write(store, {"new": X, "bad": X})
    assert found(store) == [("old", 1.0)]


def test_the_database_of_another_program_is_refused_and_left_as_it_was(path: Path) -> None:
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE chunks (name TEXT)")
        db.execute("INSERT INTO chunks VALUES ('mine')")
    db.close()
    before = path.read_bytes()
    assert_all_fail(path, AgenticRagError)
    assert path.read_bytes() == before


def test_a_file_that_is_not_a_database_is_refused_and_left_as_it_was(path: Path) -> None:
    path.write_text("notes about the vectors\n" * 100)
    before = path.read_bytes()
    assert_all_fail(path, AgenticRagError)
    assert path.read_bytes() == before


def test_a_damaged_chunk_is_an_error_that_does_not_quote_it(path: Path) -> None:
    store = SqliteVectorStore(path)
    write(store, {"c1": X})
    with sqlite3.connect(path) as db:
        db.execute('UPDATE chunks SET chunk = \'{"text": "secret"}\'')
    db.close()
    with pytest.raises(AgenticRagError, match="damaged") as caught:
        found(store)
    assert "secret" not in "".join(traceback.format_exception(caught.value))
    write(store, {"c2": X})
    assert found(store) == [("c2", 1.0)]


def test_a_file_without_its_tables_is_an_error_and_not_an_outage(path: Path) -> None:
    calls(path)[0]()
    db = sqlite3.connect(path)
    db.execute("DROP TABLE chunks")
    db.close()
    assert_all_fail(path, AgenticRagError)


def test_a_relative_path_survives_a_change_of_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = SqliteVectorStore(Path("vectors.db"))
    write(store, {"c1": X})
    monkeypatch.chdir("/")
    assert found(store) == [("c1", 1.0)]


def test_a_file_that_cannot_be_opened_is_an_outage(tmp_path: Path) -> None:
    assert_all_fail(tmp_path, BackendUnavailable)


LOCK = """
import sqlite3, sys
db = sqlite3.connect(sys.argv[1], isolation_level=None)
db.execute("BEGIN EXCLUSIVE")
print("locked", flush=True)
sys.stdin.readline()
"""


def test_a_lock_held_by_another_process_is_an_outage(path: Path) -> None:
    store = SqliteVectorStore(path, timeout=0.05)
    write(store, {"c1": X})
    assert found(store) == [("c1", 1.0)]
    with subprocess.Popen(
        [sys.executable, "-c", LOCK, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as other:
        assert other.stdout and other.stdout.readline() == "locked\n"
        assert_all_fail(path, BackendUnavailable)
        with pytest.raises(BackendUnavailable, match="locked"):
            found(store)
        other.communicate("\n", timeout=60)
    assert found(store) == [("c1", 1.0)]
