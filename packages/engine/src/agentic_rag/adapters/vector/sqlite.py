"""Vectors in a SQLite file, compared in memory with NumPy (ADR-0006)."""

import json
import math
import sqlite3
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from agentic_rag.adapters._documents import check_owner
from agentic_rag.errors import AgenticRagError, BackendUnavailable, IndexNotFound
from agentic_rag.types import Chunk, Namespace, ScoredChunk, Vector

# Written in the header of the file, to tell it from the database of another program. Change it
# together with the tables: the vectors can be computed again, so there are no migrations.
_APPLICATION_ID = 0x41525631

_TABLES = (
    # `version` changes with every write. `born` is random, because the version starts again
    # when a namespace is dropped and written again.
    """CREATE TABLE namespaces (
        name TEXT PRIMARY KEY,
        born TEXT NOT NULL,
        version INTEGER NOT NULL,
        dimension INTEGER
    ) WITHOUT ROWID""",
    # AUTOINCREMENT never uses a number again, so a row that is in memory cannot be out of date.
    """CREATE TABLE chunks (
        row INTEGER PRIMARY KEY AUTOINCREMENT,
        namespace TEXT NOT NULL,
        doc_id TEXT NOT NULL,
        chunk TEXT NOT NULL,
        vector BLOB NOT NULL
    )""",
    "CREATE INDEX chunks_document ON chunks (namespace, doc_id)",
    f"PRAGMA application_id = {_APPLICATION_ID}",
)

_FLOAT = np.dtype("<f4")

# More than the rounding error of a product in 32 bits.
_MARGIN = 1e-4


class _Matrix:
    """The vectors of one namespace, in the first `len(rows)` lines of `data`."""

    def __init__(self, born: str, dimension: int) -> None:
        self.born = born
        self.version = 0
        self.rows: NDArray[np.int64] = np.empty(0, np.int64)
        self.data: NDArray[np.float32] = np.empty((0, dimension), np.float32)

    def update(self, db: sqlite3.Connection, namespace: Namespace, version: int) -> None:
        """Read the rows that changed, and change the matrix in place."""
        found = db.execute("SELECT row FROM chunks WHERE namespace = ?", (namespace,))
        now = np.fromiter((row for (row,) in found), np.int64)
        old, count = self.rows, len(now)
        gone = np.flatnonzero(~np.isin(old, now))
        new = np.setdiff1d(now, old)
        if count > len(self.data):
            # Some room, so that the next documents do not copy everything again.
            data = np.empty((count + len(old) // 10, self.data.shape[1]), np.float32)
            data[: len(old)] = self.data[: len(old)]
            self.data = data

        # The lines to fill get the vectors after the new end first, and then the new vectors.
        # shortcut: the memory of deleted vectors stays reserved until a restart or a drop.
        fill = np.concatenate([gone, np.arange(len(old), count)])
        fill = fill[fill < count]
        last = np.setdiff1d(np.arange(count, len(old)), gone)
        self.rows = np.resize(old, count)
        self.rows[fill] = np.concatenate([old[last], new])
        self.data[fill[: len(last)]] = self.data[last]
        vectors = db.execute(
            "SELECT vector FROM chunks WHERE row IN (SELECT value FROM json_each(?)) ORDER BY row",
            (json.dumps(new.tolist()),),
        )
        for line, (vector,) in zip(fill[len(last) :], vectors, strict=True):
            self.data[line] = np.frombuffer(vector, _FLOAT)
        self.version = version

    def best(
        self, query: NDArray[np.float64], k: int, rows: NDArray[np.int64] | None
    ) -> dict[int, float]:
        """Return the score of the k best of these rows, and of those that could tie with them."""
        data = self.data[: len(self.rows)]
        lines = np.arange(len(data)) if rows is None else np.flatnonzero(np.isin(self.rows, rows))
        single = query.astype(np.float32)
        few = len(lines) < len(data) // 10
        # Copying many lines would take as much memory as the matrix.
        scores = data[lines] @ single if few else (data @ single)[lines]
        if k < len(lines):
            limit = -np.partition(-scores, k - 1)[k - 1]
            lines = lines[~(scores < limit - _MARGIN)]
        # The product of a matrix can round two equal vectors in different ways, so ties need
        # the product of each one.
        return {int(self.rows[line]): float((data[line] * query).sum()) for line in lines}


class SqliteVectorStore:
    """Vector store that survives a restart. The search is exact.

    Each call is one transaction on the file, so threads and processes can share it. The first
    search of a namespace loads its vectors, 4 KB for each one of 1,024 dimensions, and the
    next ones read only what changed. The file must be on a local disk.
    """

    def __init__(self, path: Path, *, timeout: float = 5.0) -> None:
        """Use this file, which the first write creates.

        Args:
            path: A database for vectors only.
            timeout: Seconds to wait while another thread or process writes.
        """
        self._path = path.absolute()
        self._timeout = timeout
        self._loaded: dict[Namespace, _Matrix] = {}
        self._lock = Lock()

    def replace(
        self,
        namespace: Namespace,
        doc_id: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Vector],
    ) -> None:
        """Make these the only chunks of the document.

        Raises:
            ValueError: Also if a vector has not the dimensions of the others in the namespace.
                Drop the namespace to change them.
        """
        check_owner(namespace, doc_id, chunks)
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks have {len(vectors)} vectors")
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) > 1:
            raise ValueError(f"the vectors have different dimensions: {sorted(dimensions)}")
        rows = [
            (namespace, doc_id, chunk.model_dump_json(), vector.tobytes())
            for chunk, vector in zip(chunks, _unit(vectors).astype(_FLOAT), strict=True)
        ]
        with self._write() as db:
            db.execute(
                "INSERT OR IGNORE INTO namespaces VALUES (?, ?, 0, NULL)", (namespace, uuid4().hex)
            )
            for dimension in dimensions:
                db.execute(
                    "UPDATE namespaces SET dimension = ? WHERE name = ? AND dimension IS NULL",
                    (dimension, namespace),
                )
                (expected,) = db.execute(
                    "SELECT dimension FROM namespaces WHERE name = ?", (namespace,)
                ).fetchone()
                _check_dimension(namespace, dimension, expected)
            _delete_document(db, namespace, doc_id)
            db.executemany(
                "INSERT INTO chunks (namespace, doc_id, chunk, vector) VALUES (?, ?, ?, ?)", rows
            )

    def search(
        self,
        namespace: Namespace,
        vector: Vector,
        k: int,
        *,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        """Return up to k chunks by descending cosine similarity. Ties go by chunk id."""
        if k < 0:
            raise ValueError(f"k must not be negative, got {k}")
        # One search at a time: an update changes the matrix in place, and two threads would
        # load it twice.
        with self._lock, self._read() as db:
            # Goes back only when it is complete: an error could leave half of a change in it.
            matrix = self._loaded.pop(namespace, None)
            state = (
                db
                and db.execute(
                    "SELECT born, version, dimension FROM namespaces WHERE name = ?", (namespace,)
                ).fetchone()
            )
            if not db or not state:
                raise IndexNotFound(f"namespace {namespace!r} does not exist", backend="sqlite")
            born, version, dimension = state
            if dimension is None:  # no vector was ever written
                return []
            if matrix is None or matrix.born != born:
                matrix = _Matrix(born, dimension)
            if matrix.version != version:
                matrix.update(db, namespace, version)
            self._loaded[namespace] = matrix

            _check_dimension(namespace, len(vector), dimension)
            if k == 0:
                return []
            rows = None
            if doc_ids is not None:
                found = db.execute(
                    "SELECT row FROM chunks WHERE namespace = ?"
                    " AND doc_id IN (SELECT value FROM json_each(?))",
                    (namespace, json.dumps(list(doc_ids))),
                )
                rows = np.fromiter((row for (row,) in found), np.int64)
            scores = matrix.best(_unit([vector])[0], k, rows)
            chunks = db.execute(
                "SELECT row, chunk FROM chunks WHERE row IN (SELECT value FROM json_each(?))",
                (json.dumps(list(scores)),),
            )
            hits = [
                ScoredChunk(Chunk.model_validate_json(chunk), scores[row]) for row, chunk in chunks
            ]
        # A vector that is not finite has no similarity: its score is NaN, and it goes last.
        return sorted(hits, key=lambda hit: (math.isnan(hit.score), -hit.score, hit.chunk.id))[:k]

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove every chunk of one document."""
        with self._write() as db:
            _delete_document(db, namespace, doc_id)

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""
        with self._write() as db:
            db.execute("DELETE FROM chunks WHERE namespace = ?", (namespace,))
            db.execute("DELETE FROM namespaces WHERE name = ?", (namespace,))
        with self._lock:
            self._loaded.pop(namespace, None)

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection | None]:
        """Open the file, or return None if nothing was written."""
        with _backend_errors():
            # Connecting would create the file.
            if not self._path.exists():
                yield None
                return
            with self._connect() as db:
                db.execute("BEGIN")
                yield None if self._is_empty(db) else db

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
        """Tell a new file from a vector store, and refuse everything else."""
        if db.execute("PRAGMA application_id").fetchone() == (_APPLICATION_ID,):
            return False
        if db.execute("SELECT 1 FROM sqlite_master").fetchone():
            raise AgenticRagError(
                f"{self._path} is not a vector store, or another version wrote it",
                backend="sqlite",
            )
        return True


def _unit(vectors: Sequence[Vector]) -> NDArray[np.float64]:
    """Return the vectors with length 1, so that a product is a cosine. Zero stays zero."""
    lengths = [[math.hypot(*vector) or 1.0] for vector in vectors]
    with np.errstate(invalid="ignore"):  # infinity / infinity is NaN, as it should be
        unit: NDArray[Any] = np.array(vectors, np.float64) / np.array(lengths)
    return unit


def _check_dimension(namespace: Namespace, dimension: int, expected: int) -> None:
    if dimension != expected:
        raise ValueError(f"{namespace!r} has vectors of {expected} dimensions, got {dimension}")


def _delete_document(db: sqlite3.Connection, namespace: Namespace, doc_id: str) -> None:
    db.execute("DELETE FROM chunks WHERE namespace = ? AND doc_id = ?", (namespace, doc_id))
    db.execute("UPDATE namespaces SET version = version + 1 WHERE name = ?", (namespace,))


@contextmanager
def _backend_errors() -> Iterator[None]:
    try:
        yield
    except ValidationError:
        # The original error quotes the text of the document.
        raise AgenticRagError("a chunk is damaged, ingest it again", backend="sqlite") from None
    except OSError as error:
        raise BackendUnavailable(str(error), backend="sqlite") from error
    except sqlite3.Error as error:
        # SQLITE_ERROR is a missing table or column: another try gives the same answer.
        code = getattr(error, "sqlite_errorcode", sqlite3.SQLITE_ERROR)
        outage = isinstance(error, sqlite3.OperationalError) and code != sqlite3.SQLITE_ERROR
        kind = BackendUnavailable if outage else AgenticRagError
        raise kind(str(error), backend="sqlite") from error
