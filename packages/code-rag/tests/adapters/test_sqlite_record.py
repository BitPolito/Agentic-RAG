import sqlite3
from pathlib import Path

import pytest
from agentic_rag.errors import AgenticRagError
from agentic_rag_code.adapters.sqlite import SqliteRecord


def test_it_is_a_mapping_that_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "files.db"
    record = SqliteRecord(path)
    assert dict(record) == {}
    record["b.py"] = "1"
    record["a.py"] = "2"
    record["b.py"] = "3"
    assert dict(SqliteRecord(path)) == {"a.py": "2", "b.py": "3"}
    assert len(record) == 2

    del record["b.py"]
    assert dict(SqliteRecord(path)) == {"a.py": "2"}
    with pytest.raises(KeyError):
        record["b.py"]
    with pytest.raises(KeyError):
        del record["b.py"]


def test_a_damaged_file_is_an_error_of_the_backend(tmp_path: Path) -> None:
    (tmp_path / "files.db").write_text("not a database" * 100)
    with pytest.raises(AgenticRagError):
        SqliteRecord(tmp_path / "files.db")


def test_the_database_of_another_program_is_refused_and_left_as_it_was(tmp_path: Path) -> None:
    path = tmp_path / "files.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE files (name TEXT)")
    db.close()
    before = path.read_bytes()
    with pytest.raises(AgenticRagError, match="is not a record of indexed files"):
        SqliteRecord(path)
    assert path.read_bytes() == before
