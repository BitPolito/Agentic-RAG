"""Code graph, and the record of the indexed files, in SQLite."""

import json
import sqlite3
from collections.abc import Iterator, MutableMapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal

from agentic_rag.errors import AgenticRagError, BackendUnavailable, IndexNotFound
from agentic_rag.types import Namespace

from agentic_rag_code.types import Edge, EdgeType, Symbol, SymbolKind

# Written in the header of the file, to tell it from the database of another program. Change it
# together with the tables: the graph can be built again, so there are no migrations.
_APPLICATION_ID = 0x41524731

# shortcut: the ids are repeated in every edge and index, about 217 MB for 750,000 lines of
# Python. Use integer keys if the size becomes a problem.
_TABLES = (
    "CREATE TABLE namespaces (name TEXT PRIMARY KEY) WITHOUT ROWID",
    """CREATE TABLE symbols (
        namespace TEXT NOT NULL,
        id TEXT NOT NULL,
        kind TEXT NOT NULL,
        path TEXT NOT NULL,
        qualified_name TEXT NOT NULL,
        line_start INTEGER NOT NULL,
        line_end INTEGER NOT NULL,
        PRIMARY KEY (namespace, id)
    ) WITHOUT ROWID""",
    "CREATE INDEX symbols_path ON symbols (namespace, path)",
    """CREATE TABLE edges (
        namespace TEXT NOT NULL,
        path TEXT NOT NULL,
        source TEXT NOT NULL,
        type TEXT NOT NULL,
        target TEXT NOT NULL,
        line INTEGER NOT NULL,
        unresolved INTEGER NOT NULL
    )""",
    "CREATE INDEX edges_path ON edges (namespace, path)",
    "CREATE INDEX edges_source ON edges (namespace, source)",
    "CREATE INDEX edges_target ON edges (namespace, target)",
    f"PRAGMA application_id = {_APPLICATION_ID}",
)

# One step from a list of symbols. SQLite follows the order of a CROSS JOIN, so it starts from
# the list and uses the indexes.
_STEP = {
    "out": """SELECT DISTINCT s.id, s.kind, s.path, s.qualified_name, s.line_start, s.line_end
        FROM json_each(:ids) AS known
        CROSS JOIN edges AS e ON e.namespace = :namespace AND e.source = known.value
        CROSS JOIN symbols AS s ON s.namespace = :namespace AND s.id = e.target
        WHERE NOT e.unresolved AND e.type IN (SELECT value FROM json_each(:types))
        ORDER BY s.id""",
    "in": """SELECT DISTINCT s.id, s.kind, s.path, s.qualified_name, s.line_start, s.line_end
        FROM json_each(:ids) AS known
        CROSS JOIN edges AS e ON e.namespace = :namespace AND e.target = known.value
        CROSS JOIN symbols AS s ON s.namespace = :namespace AND s.id = e.source
        WHERE NOT e.unresolved AND e.type IN (SELECT value FROM json_each(:types))
        ORDER BY s.id""",
}


class SqliteCodeGraphStore:
    """Code graph that survives a restart.

    Each call opens the file and is one transaction, so threads and processes can share it.
    """

    def __init__(self, path: Path, *, timeout: float = 5.0) -> None:
        """Use this file, which the first write creates.

        Args:
            path: A database for code graphs only.
            timeout: Seconds to wait while another thread or process writes.
        """
        self._path = path.absolute()
        self._timeout = timeout

    def replace(
        self, namespace: Namespace, path: str, symbols: Sequence[Symbol], edges: Sequence[Edge]
    ) -> None:
        """Make these the only symbols and outgoing edges of the file."""
        _check_file(path, symbols, edges)
        with self._write() as db:
            db.execute("INSERT OR IGNORE INTO namespaces VALUES (?)", (namespace,))
            _delete_file(db, namespace, path)
            db.executemany(
                "INSERT INTO symbols VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (namespace, s.id, s.kind, s.path, s.qualified_name, s.line_start, s.line_end)
                    for s in symbols
                ],
            )
            db.executemany(
                "INSERT INTO edges VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (namespace, path, e.source, e.type, e.target, e.line, e.unresolved)
                    for e in edges
                ],
            )

    def neighbors(
        self,
        namespace: Namespace,
        symbol_id: str,
        edge_types: AbstractSet[EdgeType],
        depth: int = 1,
        *,
        direction: Literal["out", "in"] = "out",
    ) -> list[Symbol]:
        """Return the symbols within depth steps, nearest first and then by id."""
        if depth < 1:
            raise ValueError(f"depth must be at least 1, got {depth}")
        if direction not in _STEP:
            raise ValueError(f"direction must be 'out' or 'in', got {direction!r}")
        types = json.dumps([EdgeType(edge_type) for edge_type in edge_types])
        found: list[Symbol] = []
        with self._read(namespace) as db:
            # A deleted symbol can still have edges that arrive from other files.
            known = db.execute(
                "SELECT id FROM symbols WHERE namespace = ? AND id = ?", (namespace, symbol_id)
            )
            ids = [row[0] for row in known]
            seen = {symbol_id}
            while ids and depth:
                step = {"namespace": namespace, "ids": json.dumps(ids), "types": types}
                rows = [row for row in db.execute(_STEP[direction], step) if row[0] not in seen]
                found += [Symbol(row[0], SymbolKind(row[1]), *row[2:]) for row in rows]
                ids = [row[0] for row in rows]
                seen.update(ids)
                depth -= 1
        return found

    def edges(self, namespace: Namespace, path: str) -> list[Edge]:
        """Return the edges that leave the symbols of one file, unresolved ones included."""
        with self._read(namespace) as db:
            rows = db.execute(
                "SELECT source, type, target, line, unresolved FROM edges"
                " WHERE namespace = ? AND path = ? ORDER BY rowid",
                (namespace, path),
            ).fetchall()
        return [
            Edge(source, EdgeType(type_), target, line, bool(unresolved))
            for source, type_, target, line, unresolved in rows
        ]

    def delete(self, namespace: Namespace, path: str) -> None:
        """Remove the symbols of one file and the edges that leave them."""
        with self._write() as db:
            _delete_file(db, namespace, path)

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""
        with self._write() as db:
            db.execute("DELETE FROM edges WHERE namespace = ?", (namespace,))
            db.execute("DELETE FROM symbols WHERE namespace = ?", (namespace,))
            db.execute("DELETE FROM namespaces WHERE name = ?", (namespace,))

    @contextmanager
    def _read(self, namespace: Namespace) -> Iterator[sqlite3.Connection]:
        absent = IndexNotFound(f"namespace {namespace!r} does not exist", backend="sqlite")
        with _backend_errors():
            # Connecting would create the file.
            if not self._path.exists():
                raise absent
            with self._connect() as db:
                db.execute("BEGIN")
                if (
                    self._is_empty(db)
                    or not db.execute(
                        "SELECT 1 FROM namespaces WHERE name = ?", (namespace,)
                    ).fetchone()
                ):
                    raise absent
                yield db

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with _backend_errors():
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                # Takes the lock now: a read that becomes a write can fail without waiting.
                db.execute("BEGIN IMMEDIATE")
                if self._is_empty(db):
                    for statement in _TABLES:
                        db.execute(statement)
                yield db
                db.execute("COMMIT")

    def _connect(self) -> closing[sqlite3.Connection]:
        # Closing without a COMMIT cancels the transaction.
        return closing(sqlite3.connect(self._path, timeout=self._timeout, isolation_level=None))

    def _is_empty(self, db: sqlite3.Connection) -> bool:
        """Tell a new file from a graph, and refuse everything else."""
        if db.execute("PRAGMA application_id").fetchone() == (_APPLICATION_ID,):
            return False
        if db.execute("SELECT 1 FROM sqlite_master").fetchone():
            raise AgenticRagError(
                f"{self._path} is not a code graph, or another version wrote it", backend="sqlite"
            )
        return True


class SqliteRecord(MutableMapping[str, str]):
    """Fingerprints of the files of one namespace, for `RepositoryIndexer`.

    Every change is saved at once, so an interrupted run loses none.
    """

    def __init__(self, path: Path) -> None:
        """Use this file, created if needed, which has nothing else in it."""
        self._path = path
        with self._open() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS files"
                " (path TEXT PRIMARY KEY, fingerprint TEXT NOT NULL) WITHOUT ROWID"
            )

    def __getitem__(self, path: str) -> str:
        """Return the fingerprint of a file."""
        with self._open() as db:
            row = db.execute("SELECT fingerprint FROM files WHERE path = ?", (path,)).fetchone()
        if row is None:
            raise KeyError(path)
        return str(row[0])

    def __setitem__(self, path: str, fingerprint: str) -> None:
        """Save the fingerprint of a file."""
        with self._open() as db:
            db.execute("INSERT OR REPLACE INTO files VALUES (?, ?)", (path, fingerprint))

    def __delitem__(self, path: str) -> None:
        """Forget a file."""
        with self._open() as db:
            if not db.execute("DELETE FROM files WHERE path = ?", (path,)).rowcount:
                raise KeyError(path)

    def __iter__(self) -> Iterator[str]:
        """Iterate over a copy of the paths."""
        with self._open() as db:
            return iter([row[0] for row in db.execute("SELECT path FROM files ORDER BY path")])

    def __len__(self) -> int:
        """Return the number of files."""
        with self._open() as db:
            return int(db.execute("SELECT count(*) FROM files").fetchone()[0])

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        with _backend_errors(), closing(sqlite3.connect(self._path, isolation_level=None)) as db:
            yield db


def _check_file(path: str, symbols: Sequence[Symbol], edges: Sequence[Edge]) -> None:
    ids = set()
    for symbol in symbols:
        if symbol.path != path:
            raise ValueError(f"{symbol.id!r} does not belong to {path!r}")
        if symbol.id in ids:
            raise ValueError(f"{symbol.id!r} is there twice")
        ids.add(symbol.id)
    for edge in edges:
        if edge.source not in ids:
            raise ValueError(f"an edge starts from {edge.source!r}, which is not in {path!r}")


def _delete_file(db: sqlite3.Connection, namespace: Namespace, path: str) -> None:
    db.execute("DELETE FROM edges WHERE namespace = ? AND path = ?", (namespace, path))
    db.execute("DELETE FROM symbols WHERE namespace = ? AND path = ?", (namespace, path))


@contextmanager
def _backend_errors() -> Iterator[None]:
    try:
        yield
    except OSError as error:
        raise BackendUnavailable(str(error), backend="sqlite") from error
    except sqlite3.Error as error:
        # SQLITE_ERROR is a missing table or column: another try gives the same answer.
        code = getattr(error, "sqlite_errorcode", sqlite3.SQLITE_ERROR)
        outage = isinstance(error, sqlite3.OperationalError) and code != sqlite3.SQLITE_ERROR
        kind = BackendUnavailable if outage else AgenticRagError
        raise kind(str(error), backend="sqlite") from error
