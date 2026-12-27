"""The file of a store in SQLite: transactions, first creation and errors."""

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

from agentic_rag.errors import AgenticRagError, BackendUnavailable


class SqliteFile:
    """A database for one kind of data only.

    Each `read` and `write` opens the file and is one transaction, so threads and processes can
    share it. The errors of SQLite and of the disk become those of the engine.
    """

    def __init__(
        self,
        path: Path,
        *,
        content: str,
        application_id: int,
        tables: Sequence[str],
        timeout: float = 5.0,
    ) -> None:
        """Remember the settings. The first write creates the file.

        Args:
            path: Where the file is.
            content: What the file is, for the error about a file that is something else.
            application_id: Written in the header of the file, to tell it from the database of
                another program. Change it together with the tables: what these files keep can be
                made again, so there are no migrations.
            tables: The statements that create the tables.
            timeout: Seconds to wait while another thread or process writes.
        """
        self._path = path.absolute()
        self._content = content
        self._application_id = application_id
        self._tables = tables
        self._timeout = timeout

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection | None]:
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
    def write(self) -> Iterator[sqlite3.Connection]:
        """Open the file, created if needed. An exception cancels every change."""
        with _backend_errors():
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                # Takes the lock now: a read that becomes a write can fail without waiting.
                db.execute("BEGIN IMMEDIATE")
                if self._is_empty(db):
                    for statement in self._tables:
                        db.execute(statement)
                    db.execute(f"PRAGMA application_id = {self._application_id}")
                yield db
                db.execute("COMMIT")

    def _connect(self) -> closing[sqlite3.Connection]:
        # Closing without a COMMIT cancels the transaction.
        return closing(sqlite3.connect(self._path, timeout=self._timeout, isolation_level=None))

    def _is_empty(self, db: sqlite3.Connection) -> bool:
        """Tell a new file from one with this content, and refuse everything else."""
        if db.execute("PRAGMA application_id").fetchone() == (self._application_id,):
            return False
        if db.execute("SELECT 1 FROM sqlite_master").fetchone():
            raise AgenticRagError(
                f"{self._path} is not {self._content}, or another version wrote it. If it is part "
                "of an old index, delete all of it, not only this file, and make it again",
                backend="sqlite",
            )
        return True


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
