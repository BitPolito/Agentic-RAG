import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from agentic_rag.adapters.memory import (
    DictCache,
    EchoLLM,
    HashEmbedder,
    InMemoryLexicalIndex,
    InMemoryParentStore,
    InMemoryVectorStore,
    PassthroughReranker,
    WhitespaceTokenCounter,
)
from agentic_rag.agent.answer_cache import AnswerCache
from agentic_rag.agent.tasks import Answer, Task, run_task
from agentic_rag.config import EvidenceConfig, RetrievalConfig
from agentic_rag.errors import BackendUnavailable
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.types import Vector
from agentic_rag_code.adapters.sqlite import SqliteCodeGraphStore
from agentic_rag_code.chunking import code_anchor
from agentic_rag_code.indexer import IndexReport, RepositoryIndexer
from agentic_rag_code.retriever import CodeRetriever
from agentic_rag_code.types import EdgeType

NS = "repo"
TASK = Task("explain", None)


class CountingEmbedder(HashEmbedder):
    """Remembers what it embedded, and fails on a text with this word."""

    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []
        self.failing = ""

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        if self.failing and any(self.failing in text for text in texts):
            raise BackendUnavailable("no memory", backend="gpu")
        self.texts += texts
        return super().embed_passages(texts)


class Setup:
    """A repository and stores that outlive each run."""

    def __init__(self, folder: Path) -> None:
        self.root = folder / "repo"
        self.root.mkdir()
        self.embedder = CountingEmbedder()
        self.vectors = InMemoryVectorStore()
        self.lexical = InMemoryLexicalIndex()
        self.parents = InMemoryParentStore()
        self.graph = SqliteCodeGraphStore(folder / "graph.db")
        self.record: dict[str, str] = {}
        self.cache = DictCache()

    def write(self, **files: str) -> None:
        for name, text in files.items():
            (self.root / f"{name}.py").write_text(text)

    def index(self, *, max_tokens: int = 200, dense: bool = True) -> IndexReport:
        self.embedder.texts.clear()
        return RepositoryIndexer(
            lexical_index=self.lexical,
            parent_store=self.parents,
            graph_store=self.graph,
            token_counter=WhitespaceTokenCounter(),
            max_tokens=max_tokens,
            record=self.record,
            dense=(self.embedder, self.vectors) if dense else None,
            cache=self.cache,
        ).index(self.root, NS)

    def found(self, word: str) -> set[str]:
        """Return the symbols found by words, after checking that every store agrees."""
        chunks = {hit.chunk.id for hit in self.lexical.search(NS, word, 100)}
        everything = self.vectors.search(NS, self.embedder.embed_query(word), 1000)
        assert chunks == {hit.chunk.id for hit in everything if word in hit.chunk.text}
        symbols = {hit.chunk.parent_id for hit in everything if word in hit.chunk.text}
        assert set(self.parents.get_many(NS, sorted(symbols))) == symbols
        return symbols

    def answer(self, question: str) -> str:
        retriever = CodeRetriever(
            embedder=self.embedder,
            vector_store=self.vectors,
            lexical_index=self.lexical,
            reranker=PassthroughReranker(),
            parent_store=self.parents,
            evidence_builder=EvidencePackBuilder(
                WhitespaceTokenCounter(), code_anchor, EvidenceConfig()
            ),
            config=RetrievalConfig(),
            graph=self.graph,
        )
        cache = AnswerCache(self.cache, "echo")
        run = run_task(TASK, NS, question, retriever=retriever, llm=EchoLLM(), cache=cache)
        *_, answer = run.pieces
        assert isinstance(answer, Answer)
        return answer.text

    def callers(self, symbol: str) -> list[str]:
        found = self.graph.neighbors(NS, f"{NS}:{symbol}", {EdgeType.CALLS}, direction="in")
        return [caller.id for caller in found]


@pytest.fixture
def repo(tmp_path: Path) -> Setup:
    setup = Setup(tmp_path)
    setup.write(
        a="def apple():\n    pass\n",
        b="from a import apple\n\n\ndef banana():\n    apple()\n    print()\n",
    )
    return setup


def test_a_repository_goes_into_every_store(repo: Setup) -> None:
    report = repo.index()

    assert repo.found("apple") == {"repo:a.py::apple", "repo:b.py::<module>", "repo:b.py::banana"}
    assert repo.callers("a.py::apple") == ["repo:b.py::banana"]
    # Edges: two definitions, the import, the call to apple, and the call to print.
    assert report == IndexReport(
        files=2, written=2, removed=0, symbols=4, edges=5, unresolved=1, cut=0, warnings=[]
    )


def test_typescript_files_are_indexed_next_to_python(repo: Setup) -> None:
    (repo.root / "card.tsx").write_text("export const Card = () => <Row>apple</Row>;\n")
    (repo.root / "api.ts").write_text("export interface Api {\n  apple: <T>(x: T) => T;\n}\n")
    report = repo.index()

    assert (report.files, report.warnings) == (4, [])
    assert repo.found("apple") >= {"repo:a.py::apple", "repo:api.ts::Api", "repo:card.tsx::Card"}
    assert repo.callers("a.py::apple") == ["repo:b.py::banana"]


def test_typescript_imports_follow_the_settings_of_the_repository(repo: Setup) -> None:
    (repo.root / "kiwi.ts").write_text("import { fig } from '@/fig';\nfig();\n")
    (repo.root / "lib").mkdir()
    (repo.root / "lib/fig.ts").write_text("export function fig() {}\n")
    settings = repo.root / "tsconfig.json"
    settings.write_text('{"compilerOptions": {"paths": {"@/*": ["./lib/*"]}}} // end\n')
    assert repo.index().warnings == []
    assert repo.callers("lib/fig.ts::fig") == ["repo:kiwi.ts::<module>"]

    settings.write_bytes(b"\xe9")
    assert [warning.split(",")[0] for warning in repo.index().warnings] == [
        "tsconfig.json: skipped"
    ]
    assert repo.callers("lib/fig.ts::fig") == []


def test_the_settings_of_typescript_are_not_read_for_python(repo: Setup) -> None:
    (repo.root / "package.json").write_bytes(b"\xe9")
    assert repo.index().warnings == []


def test_unchanged_files_are_not_embedded_again(repo: Setup) -> None:
    repo.index()
    assert repo.index().written == 0
    assert repo.embedder.texts == []

    repo.write(a="def apple():\n    return 'cherry'\n")
    assert repo.index().written == 1
    assert repo.embedder.texts == ["def apple():\n    return 'cherry'"]
    assert repo.found("cherry") == {"repo:a.py::apple"}


def test_the_edges_of_an_unchanged_file_follow_the_other_files(repo: Setup) -> None:
    repo.write(c="def apple():\n    pass\n")
    repo.index()
    repo.write(a="from c import apple\n")

    assert repo.index().written == 1
    assert repo.callers("c.py::apple") == ["repo:b.py::banana"]


def test_new_limits_or_a_new_embedder_write_every_file_again(repo: Setup) -> None:
    repo.index(dense=False)
    assert repo.index(dense=True).written == 2
    assert repo.found("banana") == {"repo:b.py::banana"}
    assert repo.index(max_tokens=2).written == 2


def test_a_file_that_disappears_leaves_every_store(repo: Setup) -> None:
    repo.index()
    (repo.root / "b.py").rename(repo.root / "c.py")

    report = repo.index()

    assert (report.written, report.removed) == (1, 1)
    assert repo.found("banana") == {"repo:c.py::banana"}
    assert repo.callers("a.py::apple") == ["repo:c.py::banana"]
    assert repo.parents.get_many(NS, ["repo:b.py::banana"]) == {}
    assert repo.graph.edges(NS, "b.py") == []
    assert set(repo.record) == {"a.py", "c.py"}


def test_a_failed_run_continues_from_the_files_that_are_complete(repo: Setup) -> None:
    repo.embedder.failing = "banana"
    with pytest.raises(BackendUnavailable):
        repo.index()
    assert repo.found("apple") == {"repo:a.py::apple"}

    repo.embedder.failing = ""
    assert repo.index().written == 1
    assert repo.found("banana") == {"repo:b.py::banana"}
    assert repo.callers("a.py::apple") == ["repo:b.py::banana"]


def test_embeddings_that_fail_leave_the_old_version(repo: Setup) -> None:
    repo.index()
    repo.write(b="def banana():\n    return 'cherry'\n")
    repo.embedder.failing = "cherry"
    with pytest.raises(BackendUnavailable):
        repo.index()
    assert repo.found("apple") == {"repo:a.py::apple", "repo:b.py::<module>", "repo:b.py::banana"}


@pytest.mark.parametrize("store", ["vectors", "lexical", "parents"])
@pytest.mark.parametrize("method", ["replace", "delete"])
def test_an_interruption_between_two_stores_is_repaired(
    repo: Setup, monkeypatch: pytest.MonkeyPatch, store: str, method: str
) -> None:
    repo.index()
    before = {name: (repo.root / f"{name}.py").read_text() for name in "ab"}
    repo.write(a="def cherry():\n    pass\n")

    def interrupt(*_: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(getattr(repo, store), method, interrupt)
        with pytest.raises(KeyboardInterrupt):
            repo.index()

    # The old text is back, so only the record can tell that the stores are not complete.
    repo.write(**before)
    assert repo.index().written == 1
    assert "repo:a.py::apple" in repo.found("apple")
    assert repo.found("cherry") == set()


def test_an_interrupted_removal_is_repeated(repo: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    repo.index()
    (repo.root / "b.py").unlink()

    def interrupt(*_: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(repo.graph, "delete", interrupt)
        with pytest.raises(KeyboardInterrupt):
            repo.index()

    assert repo.index().removed == 1
    assert repo.callers("a.py::apple") == []


def test_a_bad_file_does_not_stop_the_run(repo: Setup) -> None:
    repo.index()
    (repo.root / "b.py").write_bytes(b"x = '\xe9'\n")
    repo.write(c="def cherry():\n    pass\n\n\ndef (:\n")

    report = repo.index()

    assert (report.files, report.removed) == (2, 1)
    assert [warning.split(",")[0] for warning in report.warnings] == [
        "b.py: skipped",
        "c.py: it has syntax errors",
    ]
    assert repo.found("cherry")
    assert repo.found("banana") == set()  # its old text is not what the file says now


def test_a_file_that_cannot_be_opened_is_skipped(repo: Setup) -> None:
    (repo.root / "b.py").chmod(0)
    try:
        (repo.root / "b.py").read_bytes()
    except PermissionError:
        assert repo.index().warnings[0].startswith("b.py: skipped")
    else:
        pytest.skip("this user can read every file")


def test_a_name_that_is_not_utf8_is_skipped(repo: Setup) -> None:
    try:
        Path(os.fsdecode(os.fsencode(repo.root) + b"/caf\xe9.py")).write_text("x = 1\n")
    except OSError:
        pytest.skip("this file system accepts only UTF-8 names")
    report = repo.index()
    assert report.files == 2
    assert "skipped" in report.warnings[0]


def test_files_with_statements_that_are_cut_are_counted(repo: Setup) -> None:
    repo.write(a="x = [\n" + "    1, 2, 3,\n" * 5 + "]\n")
    assert repo.index(max_tokens=6).cut == 1


def test_a_folder_without_source_does_not_empty_the_index(repo: Setup, tmp_path: Path) -> None:
    repo.index()
    repo.root = tmp_path / "wrong"
    repo.root.mkdir()
    with pytest.raises(ValueError, match="no source file"):
        repo.index()
    assert repo.found("banana") == {"repo:b.py::banana"}


def test_an_invalid_namespace_is_refused(repo: Setup) -> None:
    indexer = RepositoryIndexer(
        repo.lexical, repo.parents, repo.graph, WhitespaceTokenCounter(), 200, repo.record
    )
    with pytest.raises(ValueError, match="pattern"):
        indexer.index(repo.root, "Not/A slug")


def test_changed_code_gets_a_new_answer(repo: Setup) -> None:
    repo.index()
    assert "return 'cherry'" not in repo.answer("apple")

    repo.write(a="def apple():\n    return 'cherry'\n")
    repo.index()
    assert "return 'cherry'" in repo.answer("apple")


def test_answers_are_forgotten_once_after_the_last_write(
    repo: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    for part, method in ((repo.lexical, "replace"), (repo.graph, "replace"), (repo.cache, "drop")):
        original = getattr(part, method)

        def spy(*args: object, name: str = method, original: Any = original) -> None:
            calls.append(name)
            original(*args)

        monkeypatch.setattr(part, method, spy)
    repo.index()
    assert calls == ["replace"] * 4 + ["drop"]


def test_answers_are_forgotten_by_the_run_after_a_failed_one(
    repo: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.index()
    repo.answer("apple")
    repo.write(a="def apple():\n    return 'cherry'\n")

    def fail(*_: object) -> None:
        raise BackendUnavailable("no connection", backend="redis")

    with monkeypatch.context() as patch:
        patch.setattr(repo.cache, "drop", fail)
        with pytest.raises(BackendUnavailable):
            repo.index()

    assert repo.index().written == 0
    assert "return 'cherry'" in repo.answer("apple")
