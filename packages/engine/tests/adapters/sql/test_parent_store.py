"""The same tests on SQLite and PostgreSQL.

PostgreSQL needs `TEST_POSTGRES_URL`, the address of a database for tests only: its table of
parents is deleted.
"""

import os
import traceback
from collections.abc import Iterator
from pathlib import Path

import pytest
from agentic_rag.adapters.sql.parent_store import METADATA, PARENTS, SqlParentStore
from agentic_rag.errors import AgenticRagError, BackendUnavailable
from agentic_rag.testing.conformance import DOC, NAMESPACE, ParentStoreConformance
from agentic_rag.types import ParentChunk
from sqlalchemy import Engine, MetaData, create_engine, inspect


@pytest.fixture(params=["sqlite", "postgresql"])
def engine(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Engine]:
    url = f"sqlite:///{tmp_path / 'parents.db'}"
    if request.param == "postgresql":
        url = os.environ.get("TEST_POSTGRES_URL", "")
        if not url and os.environ.get("CI"):
            pytest.fail("CI must test PostgreSQL, but TEST_POSTGRES_URL is not set")
        if not url:
            pytest.skip("TEST_POSTGRES_URL is not set, PostgreSQL is not tested")
    engine = create_engine(url)
    METADATA.drop_all(engine)
    METADATA.create_all(engine)
    yield engine
    METADATA.drop_all(engine)
    engine.dispose()


@pytest.fixture
def store(engine: Engine) -> SqlParentStore:
    return SqlParentStore(engine)


class TestSqlParentStore(ParentStoreConformance):
    @pytest.fixture
    def store(self, engine: Engine) -> SqlParentStore:
        return SqlParentStore(engine)


def parent(parent_id: str, text: str = "text", doc_id: str = DOC) -> ParentChunk:
    return ParentChunk(id=parent_id, doc_id=doc_id, namespace=NAMESPACE, text=text)


def test_a_replace_that_fails_leaves_the_old_parents(store: SqlParentStore) -> None:
    store.replace(NAMESPACE, DOC, [parent("p1", "old"), parent("p2", "old")])
    # The delete and the first insert work, the last insert does not.
    with pytest.raises(AgenticRagError) as caught:
        store.replace(NAMESPACE, DOC, [parent("p3"), parent("p4"), parent("p4")])
    assert not isinstance(caught.value, BackendUnavailable)
    assert store.get_many(NAMESPACE, ["p1", "p2", "p3", "p4"]) == {
        "p1": parent("p1", "old"),
        "p2": parent("p2", "old"),
    }


def test_a_document_cannot_take_the_parent_of_another(store: SqlParentStore) -> None:
    store.replace(NAMESPACE, DOC, [parent("p1", "mine")])
    with pytest.raises(AgenticRagError):
        store.replace(NAMESPACE, "other.md", [parent("p1", "theirs", doc_id="other.md")])
    assert store.get_many(NAMESPACE, ["p1"]) == {"p1": parent("p1", "mine")}


def test_errors_do_not_contain_the_text_of_a_document(store: SqlParentStore) -> None:
    text = "secret"  # not in the call below, because a traceback quotes the code
    with pytest.raises(AgenticRagError) as caught:
        store.replace(NAMESPACE, DOC, [parent("p1", text)] * 2)
    assert "secret" not in "".join(traceback.format_exception(caught.value))


def test_parents_are_there_after_a_restart(engine: Engine) -> None:
    SqlParentStore(engine).replace(NAMESPACE, DOC, [parent("p1")])
    engine.dispose()
    assert SqlParentStore(engine).get_many(NAMESPACE, ["p1"]) == {"p1": parent("p1")}


def test_the_store_never_creates_its_table(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    with pytest.raises(AgenticRagError, match="no such table"):
        SqlParentStore(engine).replace(NAMESPACE, DOC, [parent("p1")])
    assert inspect(engine).get_table_names() == []


def test_an_application_can_add_the_table_to_its_own_metadata(tmp_path: Path) -> None:
    metadata = MetaData()
    PARENTS.to_metadata(metadata)
    engine = create_engine(f"sqlite:///{tmp_path / 'app.db'}")
    metadata.create_all(engine)
    SqlParentStore(engine).replace(NAMESPACE, DOC, [parent("p1")])
    assert SqlParentStore(engine).get_many(NAMESPACE, ["p1"]) == {"p1": parent("p1")}


@pytest.mark.parametrize(
    "url",
    ["sqlite:////absent/parents.db", "postgresql+psycopg://user@127.0.0.1:1/db?connect_timeout=2"],
)
def test_a_database_that_cannot_be_reached_is_an_outage(url: str) -> None:
    store = SqlParentStore(create_engine(url))
    for call in (
        lambda: store.replace(NAMESPACE, DOC, [parent("p1")]),
        lambda: store.get_many(NAMESPACE, ["p1"]),
        lambda: store.delete(NAMESPACE, DOC),
        lambda: store.drop(NAMESPACE),
    ):
        with pytest.raises(BackendUnavailable) as caught:
            call()
        assert caught.value.__cause__
