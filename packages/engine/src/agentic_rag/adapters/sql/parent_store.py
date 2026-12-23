"""Parent chunks in the application's database.

The application creates the table, because it owns the database and its migrations. With
Alembic, add `METADATA` to `target_metadata`, or copy the table with `PARENTS.to_metadata`.
Without migrations, call `METADATA.create_all(engine)` once.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from sqlalchemy import (
    Column,
    Connection,
    Delete,
    Engine,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    delete,
    insert,
    select,
)
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from agentic_rag.adapters._documents import check_owner
from agentic_rag.errors import AgenticRagError, BackendUnavailable
from agentic_rag.types import Namespace, ParentChunk

METADATA = MetaData()
PARENTS = Table(
    "agentic_rag_parents",
    METADATA,
    Column("namespace", Text, primary_key=True),
    Column("id", Text, primary_key=True),
    Column("doc_id", Text, nullable=False),
    Column("text", Text, nullable=False),
    Column("section", Text),
    Column("page", Integer),
    Column("slide", Integer),
    Index("ix_agentic_rag_parents_document", "namespace", "doc_id"),
)


class SqlParentStore:
    """Parent store on SQLite or PostgreSQL. Each call is one transaction."""

    def __init__(self, engine: Engine) -> None:
        """Use the database of this engine, which must already have the table."""
        self._engine = engine

    def replace(self, namespace: Namespace, doc_id: str, parents: Sequence[ParentChunk]) -> None:
        """Make these the only parents of the document."""
        check_owner(namespace, doc_id, parents)
        with self._transaction() as connection:
            connection.execute(_document(namespace, doc_id))
            if parents:
                connection.execute(insert(PARENTS), [parent.model_dump() for parent in parents])

    def get_many(self, namespace: Namespace, ids: Sequence[str]) -> dict[str, ParentChunk]:
        """Return the parents found, keyed by id."""
        query = select(PARENTS).where(PARENTS.c.namespace == namespace, PARENTS.c.id.in_(ids))
        with self._transaction() as connection:
            rows = connection.execute(query).mappings().all()
        return {row["id"]: ParentChunk.model_validate(dict(row)) for row in rows}

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove every parent of one document."""
        with self._transaction() as connection:
            connection.execute(_document(namespace, doc_id))

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""
        with self._transaction() as connection:
            connection.execute(delete(PARENTS).where(PARENTS.c.namespace == namespace))

    @contextmanager
    def _transaction(self) -> Iterator[Connection]:
        try:
            with self._engine.begin() as connection:
                yield connection
        except SQLAlchemyError as error:
            outage = isinstance(error, (OperationalError, InterfaceError, PoolTimeoutError))
            # The error of SQLAlchemy also has the parameters, which are the texts. As a cause
            # it would put them in the log.
            reason = error.orig if isinstance(error, DBAPIError) else error
            kind = BackendUnavailable if outage else AgenticRagError
            raise kind(str(reason), backend="sql") from reason


def _document(namespace: Namespace, doc_id: str) -> Delete:
    return delete(PARENTS).where(PARENTS.c.namespace == namespace, PARENTS.c.doc_id == doc_id)
