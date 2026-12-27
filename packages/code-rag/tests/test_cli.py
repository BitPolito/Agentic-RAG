import os
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from types import ModuleType

import pytest
from agentic_rag.adapters.memory import HashEmbedder, WhitespaceTokenCounter
from agentic_rag.types import Vector
from agentic_rag_code import cli

WORDS_ONLY = "dense search skipped: arag-code: this command searches by words only\n"


class Command:
    def __init__(self, folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
        self.repo = folder / "repo"
        self.repo.mkdir()
        self.index_dir = folder / "index"
        self._capsys = capsys

    def run(self, *arguments: str) -> tuple[int, str, str]:
        code = cli.main([*arguments, "--index-dir", str(self.index_dir)])
        captured = self._capsys.readouterr()
        return code, captured.out, captured.err

    def index(self, *options: str) -> tuple[int, str, str]:
        return self.run("index", str(self.repo), "--namespace", "demo", *options)

    def query(self, question: str, *options: str) -> tuple[int, str, str]:
        return self.run("query", question, "--namespace", "demo", *options)


@pytest.fixture
def command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Command:
    command = Command(tmp_path, capsys)
    (command.repo / "a.py").write_text("def apple():\n    pass\n")
    (command.repo / "b.py").write_text(
        "from a import apple\n\n\ndef banana():\n    '''A yellow fruit.'''\n    apple()\n"
    )
    return command


def test_index_then_query(command: Command) -> None:
    code, out, err = command.index()
    assert (code, err) == (0, "")
    assert out.startswith("2 files (2 written, 0 removed), 4 symbols, 4 edges (0 unresolved) in ")
    assert command.index()[1].startswith("2 files (0 written, 0 removed)")

    assert command.query("yellow") == (
        0,
        "demo:b.py::banana  b.py:4-6\n  demo:a.py::apple  a.py:1-2\n",
        WORDS_ONLY,
    )
    assert command.query("nothingliketh1s") == (0, "nothing found\n", WORDS_ONLY)


def test_query_finds_the_parts_of_a_name(command: Command) -> None:
    (command.repo / "a.py").write_text("def readUtf8Text():\n    pass\n")
    command.index()
    assert command.query("utf")[1] == "demo:a.py::readUtf8Text  a.py:1-2\n"


def test_the_best_match_is_printed_first(command: Command) -> None:
    alike = "".join(f"def f{n}():\n    return plum_cake(plum)\n\n\n" for n in range(3))
    other = "def other():\n    # Not like the ones above, but for one plum.\n    return 1\n"
    (command.repo / "a.py").write_text(alike + other)
    command.index()
    lines = command.query("plum cake")[1].splitlines()
    assert [line.split("::")[1].split()[0] for line in lines] == ["f0", "f1", "f2", "other"]


def test_a_symbol_is_printed_once_and_long_lists_are_cut(command: Command) -> None:
    (command.repo / "a.py").write_text("def apple():\n" + "    apple_pie = 'apple tart'\n" * 300)
    callers = "".join(f"\n\ndef f{i:02}():\n    apple()\n" for i in range(12))
    (command.repo / "b.py").write_text("from a import apple\n" + callers)
    command.index()

    out = command.query("tart")[1]

    assert out.count("demo:a.py::apple  ") == 1
    assert out.count("  demo:b.py::f") == 10


def test_results_that_do_not_fit_are_announced(command: Command) -> None:
    for name in "abcde":
        body = f"    {name} = 'plum'\n" * 260
        (command.repo / f"{name}.py").write_text(f"def {name}():\n" + body)
    command.index()
    err = command.query("plum")[2]
    assert err == WORDS_ONLY + "some results are left out, to stay under 2000 words\n"


def test_statements_that_are_cut_are_counted(command: Command) -> None:
    (command.repo / "a.py").write_text("x = [\n" + "    1, 2, 3,\n" * 200 + "]\n")
    assert command.index()[1].endswith(
        "\n1 files have statements over 400 words, cut into several chunks\n"
    )


def test_errors_are_one_message(command: Command) -> None:
    assert command.query("x") == (1, "", "arag-code: bm25: namespace 'demo' does not exist\n")

    for path in command.repo.iterdir():
        path.unlink()
    code, out, err = command.index()
    assert (code, out) == (1, "")
    assert err.startswith("arag-code: no source file to index in ")

    command.repo.rmdir()
    code, _, err = command.index()
    assert code == 1
    assert "No such file" in err


def test_an_index_of_another_version_has_to_be_deleted_whole(command: Command) -> None:
    command.index()
    with closing(sqlite3.connect(command.index_dir / "demo.files.db")) as db:
        db.execute("PRAGMA application_id = 0")
    code, out, err = command.index()
    assert (code, out) == (1, "")
    assert "delete all of it, not only this file" in err


def test_a_missing_backend_says_what_to_install(
    command: Command, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "agentic_rag.adapters.sql.parent_store", None)
    assert command.index() == (
        1,
        "",
        "arag-code: this command needs the `cli` extra of agentic-rag-code\n",
    )


def test_an_interruption_is_not_a_traceback(
    command: Command, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("agentic_rag_code.indexer.RepositoryIndexer.index", interrupt)
    code, _, err = command.index()
    assert code == 130
    assert "continues from here" in err


def test_text_of_the_repository_cannot_control_the_terminal(command: Command) -> None:
    (command.repo / "\x1b[2Jc\u202e.py").write_text("def cherry():\n    pass\n")
    (command.repo / "\x1b[31md\n.py").write_bytes(b"\xff")

    err = command.index()[2]
    out = command.query("cherry")[1]

    assert err == "\\x1b[31md\\n.py: skipped, its encoding is unknown or wrong\n"
    assert out.splitlines()[0] == "demo:\\x1b[2Jc\\u202e.py::cherry  \\x1b[2Jc\\u202e.py:1-2"


def test_a_bad_namespace_is_refused(command: Command) -> None:
    with pytest.raises(SystemExit):
        command.run("query", "x", "--namespace", "../other")


def test_the_index_is_private(command: Command) -> None:
    command.index()
    assert command.index_dir.stat().st_mode & 0o077 == 0


class FruitEmbedder(HashEmbedder):
    """Knows that a banana is a tropical snack. It accepts few words and counts the passages."""

    embedded = 0

    def __init__(self, model_name: str) -> None:
        super().__init__(dimension=2, max_tokens=50)

    def count(self, text: str) -> int:
        return WhitespaceTokenCounter().count(text)

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        FruitEmbedder.embedded += len(texts)
        return super().embed_passages(texts)

    def embed_query(self, text: str) -> Vector:
        super().embed_query(text)  # refuses a long text
        # The cosine of unlike texts is 0.8: those of real models are close to each other too.
        return [1.0, 0.0] if "banana()" in text or "tropical" in text else [0.8, 0.6]


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("embedder")
    module.SentenceTransformerEmbedder = FruitEmbedder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agentic_rag.adapters.local.embedder", module)
    monkeypatch.setattr(FruitEmbedder, "embedded", 0)


@pytest.mark.usefixtures("model")
def test_semantic_finds_code_that_shares_no_word_with_the_question(command: Command) -> None:
    assert command.index("--semantic")[2] == ""
    code, out, err = command.query("tropical snack", "--semantic")
    assert (code, err) == (0, "")
    assert out.startswith("demo:b.py::banana  b.py:4-6\n")


@pytest.mark.usefixtures("model")
def test_a_shared_word_does_not_hide_the_meaning(command: Command) -> None:
    command.index("--semantic")
    out = command.query("import a tropical snack", "--semantic")[1]
    assert out.startswith("demo:b.py::banana ")


@pytest.mark.usefixtures("model")
def test_semantic_embeds_only_what_changed_and_nothing_for_a_query(command: Command) -> None:
    command.index("--semantic")
    first = FruitEmbedder.embedded
    (command.repo / "a.py").write_text("def apple():\n    return 1\n")
    assert command.index("--semantic")[1].startswith("2 files (1 written, 0 removed)")
    assert 0 < FruitEmbedder.embedded - first < first

    before = FruitEmbedder.embedded
    command.query("tropical snack", "--semantic")
    assert FruitEmbedder.embedded == before


@pytest.mark.usefixtures("model")
def test_the_semantic_index_is_apart_from_the_one_of_words(command: Command) -> None:
    command.index()
    assert command.query("yellow", "--semantic")[::2] == (
        1,
        "arag-code: bm25: namespace 'demo' does not exist\n",
    )

    command.index("--semantic")
    (command.repo / "b.py").unlink()
    command.index()  # does not touch the other index
    assert command.query("yellow")[1] == "nothing found\n"
    assert "::banana" in command.query("yellow", "--semantic")[1]
    command.index("--semantic")
    assert "::banana" not in command.query("yellow", "--semantic")[1]


@pytest.mark.usefixtures("model")
def test_semantic_chunks_fit_in_the_model(command: Command) -> None:
    (command.repo / "a.py").write_text("x = [\n" + "    1, 2, 3,\n" * 200 + "]\n")
    code, out, _ = command.index("--semantic")
    assert code == 0
    assert "over 50 tokens" in out


def test_semantic_without_its_extra_says_what_to_install(
    command: Command, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "agentic_rag.adapters.local.embedder", None)
    message = "arag-code: --semantic needs the `semantic` extra of agentic-rag-code\n"
    assert command.index("--semantic") == (1, "", message)


@pytest.mark.skipif("TEST_EMBEDDING_MODEL" not in os.environ, reason="needs a real model")
def test_semantic_with_a_real_model(command: Command, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "MODEL", os.environ["TEST_EMBEDDING_MODEL"])
    # No code that is left shares a word with the question.
    (command.repo / "b.py").unlink()
    (command.repo / "a.py").write_text(
        "def fetch(url):\n    return urlopen(url).read()\n\n\n"
        "def total(prices):\n    return sum(prices)\n"
    )
    assert command.index("--semantic")[0] == 0
    code, out, err = command.query("download a web page", "--semantic")
    assert code == 0
    assert "skipped" not in err  # the library writes its progress there
    assert out.startswith("demo:a.py::fetch ")
