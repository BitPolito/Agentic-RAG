"""The retriever on small repositories, indexed with the real parser, graph and stores."""

from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from textwrap import dedent
from typing import Any

import pytest
from agentic_rag.adapters.lexical.bm25 import BM25Index
from agentic_rag.adapters.memory import (
    EchoLLM,
    HashEmbedder,
    InMemoryParentStore,
    InMemoryVectorStore,
    PassthroughReranker,
    WhitespaceTokenCounter,
)
from agentic_rag.agent.tasks import Task, run_task
from agentic_rag.config import EvidenceConfig, RetrievalConfig
from agentic_rag.errors import AgenticRagError, BackendUnavailable, IndexNotFound
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.retrieval.hybrid import HybridRetriever, RetrievalResult
from agentic_rag_code.adapters.sqlite import SqliteCodeGraphStore
from agentic_rag_code.chunking import chunk_file, code_anchor
from agentic_rag_code.graph import build_graph
from agentic_rag_code.parsers.python import extract, statement_lines
from agentic_rag_code.retriever import CodeRetriever, ExpansionConfig
from agentic_rag_code.tokenizer import tokenize_code

NS = "shop"
QUESTION = "parse invoice"
COUNTER = WhitespaceTokenCounter()

INVOICES = """
    from lines import split

    def parse_invoice(text):
        return split(text)

    def load(path):
        return parse_invoice(path.read_text())

    def unrelated():
        return 1
"""
LINES = """
    def split(text):
        return strip(text).splitlines()

    def strip(text):
        return text.strip()
"""
SHOP = {"invoices.py": INVOICES, "lines.py": LINES}

Make = Callable[..., CodeRetriever]


@pytest.fixture
def make(tmp_path: Path) -> Make:
    """Return a function that indexes a repository."""

    def make(
        sources: dict[str, str],
        *,
        top_k: int = 1,
        max_tokens: int = 2000,
        depth: int = 1,
        max_neighbors: int = 10,
    ) -> CodeRetriever:
        embedder, vectors = HashEmbedder(max_tokens=10_000), InMemoryVectorStore()
        lexical, parents = BM25Index(tokenizer=tokenize_code), InMemoryParentStore()
        graph = SqliteCodeGraphStore(tmp_path / "graph.db")
        texts = {path: dedent(source).lstrip("\n") for path, source in sources.items()}
        files = {path: extract(path, text) for path, text in texts.items()}
        for path, (symbols, edges) in build_graph(NS, files.values()).items():
            chunked = chunk_file(
                files[path],
                texts[path],
                statement_lines(texts[path]),
                repo=NS,
                namespace=NS,
                counter=COUNTER,
                max_tokens=400,
            )
            chunks = chunked.chunks
            vectors.replace(NS, path, chunks, embedder.embed_passages([c.text for c in chunks]))
            lexical.replace(NS, path, chunks)
            parents.replace(NS, path, chunked.parents)
            graph.replace(NS, path, symbols, edges)
        return CodeRetriever(
            embedder=embedder,
            vector_store=vectors,
            lexical_index=lexical,
            reranker=PassthroughReranker(),
            parent_store=parents,
            evidence_builder=EvidencePackBuilder(
                COUNTER, code_anchor, EvidenceConfig(max_tokens=max_tokens)
            ),
            config=RetrievalConfig(top_k=top_k, mmr_lambda=1, dense_weight=0.1, lexical_weight=0.9),
            graph=graph,
            expansion=ExpansionConfig(depth=depth, max_neighbors=max_neighbors),
        )

    return make


def search_alone(retriever: CodeRetriever, question: str = QUESTION) -> RetrievalResult:
    engine = {f.name: getattr(retriever, f.name) for f in fields(HybridRetriever)}
    return HybridRetriever(**engine).retrieve(NS, question)


def names(result: RetrievalResult) -> list[str]:
    return [(chunk.anchor.symbol or "").split("::")[1] for chunk in result.pack.chunks]


def test_what_the_found_symbol_calls_and_what_calls_it_come_after_it(make: Make) -> None:
    retriever = make(SHOP)
    result = retriever.retrieve(NS, QUESTION)
    pack = result.pack

    assert names(result) == ["parse_invoice", "split", "load"]
    assert result.warnings == []
    assert pack.chunks[:1] == search_alone(retriever).pack.chunks
    anchor = pack.chunks[1].anchor
    assert (anchor.file_path, anchor.symbol) == ("lines.py", "shop:lines.py::split")
    assert (anchor.line_start, anchor.line_end) == (1, 2)
    assert anchor.citation_label == "lines.py:1-2"
    assert pack.deduped_passages[1] == "def split(text):\n    return strip(text).splitlines()"
    assert pack.sources == ["invoices.py", "lines.py"]
    assert pack.total_tokens_estimate == COUNTER.count(pack.context_block())
    assert len(set(pack.ordering)) == len(pack.chunks)
    assert max(pack.ordering) < pack.total_candidates


def test_depth_and_number_of_neighbours_are_settings(make: Make) -> None:
    assert names(make(SHOP, depth=2).retrieve(NS, QUESTION))[1:] == ["split", "load", "strip"]
    assert names(make(SHOP, max_neighbors=1).retrieve(NS, QUESTION))[1:] == ["split"]
    retriever = make(SHOP, max_neighbors=0)
    assert retriever.retrieve(NS, QUESTION) == search_alone(retriever)


def test_a_function_with_many_callers_leaves_room_for_the_others(
    make: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    callers = "".join(f"def a{n}():\n    return parse_invoice()\n\n" for n in range(300))
    sources = {
        "hub.py": f"def parse_invoice():\n    'Parse one invoice.'\n\n{callers}",
        "other.py": "def invoice_total():\n    return add()\n\ndef add():\n    return 2\n",
    }
    retriever = make(sources, top_k=2, max_neighbors=4)
    asked: list[int] = []
    get_many = InMemoryParentStore.get_many

    def spy(self: InMemoryParentStore, namespace: str, ids: list[str]) -> Any:
        asked.append(len(ids))
        return get_many(self, namespace, ids)

    monkeypatch.setattr(InMemoryParentStore, "get_many", spy)
    result = retriever.retrieve(NS, "parse invoice total")
    assert set(names(result)[:2]) == {"parse_invoice", "invoice_total"}
    assert "add" in names(result)
    assert len(result.pack.chunks) == 2 + 4
    assert asked == [2, 4]


def test_a_cycle_gives_each_symbol_once(make: Make) -> None:
    source = """
        def parse_invoice():
            parse_invoice()
            second()

        def second():
            third()

        def third():
            parse_invoice()
            second()
    """
    result = make({"a.py": source}, depth=5).retrieve(NS, QUESTION)
    assert sorted(names(result)) == ["parse_invoice", "second", "third"]


def test_a_neighbour_that_the_search_found_is_there_once(make: Make) -> None:
    retriever = make(SHOP, top_k=2, max_neighbors=1)
    question = "splitlines strip"
    alone = names(search_alone(retriever, question))
    assert sorted(alone) == ["split", "strip"]
    assert names(retriever.retrieve(NS, question)) == [*alone, "parse_invoice"]


def test_a_neighbour_inside_a_shown_class_is_not_repeated(make: Make) -> None:
    source = """
        class ParseInvoice:
            kind = make_kind()
            parse_invoice = "parse invoice"

            def clean(self):
                return 1

        def make_kind():
            return ParseInvoice.clean(None)
    """
    result = make({"a.py": source}, depth=2).retrieve(NS, QUESTION)
    assert names(result) == ["ParseInvoice", "make_kind"]


def test_a_file_that_calls_the_found_symbol_is_not_added_whole(make: Make) -> None:
    retriever = make(SHOP | {"main.py": "import lines\n\nlines.split('a')\n"})
    result = retriever.retrieve(NS, "splitlines")
    assert names(result) == ["split", "strip", "parse_invoice"]


def test_neighbours_never_replace_or_change_what_the_search_found(make: Make) -> None:
    added = 0
    for max_tokens in range(1, 80):
        retriever = make(SHOP, top_k=2, max_tokens=max_tokens, depth=2)
        alone, result = search_alone(retriever), retriever.retrieve(NS, QUESTION)
        count = len(alone.pack.chunks)
        assert result.pack.chunks[:count] == alone.pack.chunks
        assert result.pack.deduped_passages[:count] == alone.pack.deduped_passages
        assert result.pack.total_tokens_estimate <= max_tokens
        if alone.pack.truncated:
            assert result == alone
        added += len(result.pack.chunks) > count
    assert added


def test_a_found_symbol_that_does_not_fit_is_not_replaced(make: Make) -> None:
    long = "\n".join(f"    x{n} = {n}" for n in range(50))
    source = "def parse_invoice():\n    small()\n\ndef small():\n    return 1\n\n"
    source += f"def invoice():\n{long}\n"
    retriever = make({"a.py": source}, top_k=2, max_tokens=40)
    result = retriever.retrieve(NS, QUESTION)
    assert result.pack.truncated
    assert names(result) == ["parse_invoice"]


def test_a_neighbour_that_does_not_fit_leaves_its_place_to_a_smaller_one(make: Make) -> None:
    long = "\n".join(f"    x{n} = {n}" for n in range(50))
    source = f"def parse_invoice():\n    big()\n    small()\n\ndef big():\n{long}\n\n"
    source += "def small():\n    return 1\n"
    result = make({"a.py": source}, max_tokens=40).retrieve(NS, QUESTION)
    assert names(result) == ["parse_invoice", "small"]


def test_a_symbol_of_the_graph_without_text_is_a_warning(make: Make) -> None:
    retriever = make(SHOP)
    retriever.parent_store.delete(NS, "lines.py")
    result = retriever.retrieve(NS, QUESTION)
    assert names(result) == ["parse_invoice", "load"]
    assert result.warnings == ["symbols of the graph without text: shop:lines.py::split"]


def test_a_found_symbol_that_is_not_in_the_graph_has_no_neighbours(make: Make) -> None:
    retriever = make(SHOP)
    retriever.graph.delete(NS, "invoices.py")
    assert retriever.retrieve(NS, QUESTION) == search_alone(retriever)


def test_an_empty_graph_gives_the_result_of_the_search(make: Make) -> None:
    retriever = make(SHOP)
    for path in SHOP:
        retriever.graph.replace(NS, path, [], [])
    assert retriever.retrieve(NS, QUESTION) == search_alone(retriever)


@pytest.mark.parametrize("error", [BackendUnavailable, IndexNotFound])
def test_without_the_graph_the_search_goes_on_with_a_warning(
    make: Make, monkeypatch: pytest.MonkeyPatch, error: type[AgenticRagError]
) -> None:
    def down(*args: object, **kwargs: object) -> None:
        raise error("no graph", backend="sqlite")

    retriever = replace(make(SHOP), warnings=["no reranker"])
    alone = search_alone(retriever)
    monkeypatch.setattr(SqliteCodeGraphStore, "neighbors", down)
    result = retriever.retrieve(NS, QUESTION)
    assert result.pack == alone.pack
    assert result.warnings == ["no reranker", "the graph is not used: sqlite: no graph"]


def test_a_graph_that_was_never_built_is_a_warning(make: Make) -> None:
    retriever = make(SHOP)
    retriever.graph.drop(NS)
    result = retriever.retrieve(NS, QUESTION)
    assert result.pack == search_alone(retriever).pack
    assert len(result.warnings) == 1


def test_a_task_with_two_searches_can_use_it(make: Make) -> None:
    retriever = make(SHOP, max_tokens=60)
    task = Task("compare", None, queries=lambda question: question.split(" vs "))
    started = run_task(task, NS, "parse invoice vs unrelated", retriever=retriever, llm=EchoLLM())
    found = names(RetrievalResult(started.pack, []))
    assert {"parse_invoice", "unrelated", "split", "load"} == set(found)
    assert started.pack.total_tokens_estimate <= 60


@pytest.mark.parametrize("settings", [{"depth": 0}, {"max_neighbors": -1}])
def test_invalid_settings_are_refused(settings: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="greater than or equal"):
        ExpansionConfig(**settings)
