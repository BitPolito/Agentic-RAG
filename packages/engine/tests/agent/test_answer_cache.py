"""Tasks with a cache: what is reused, what is not, and what happens when the cache fails."""

import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

import agentic_rag
import pytest
from agentic_rag.adapters.memory import DictCache, WhitespaceTokenCounter
from agentic_rag.agent.answer_cache import AnswerCache
from agentic_rag.agent.tasks import Answer, Task, TaskRun, run_task
from agentic_rag.errors import BackendUnavailable
from agentic_rag.generation.citations import Citation
from agentic_rag.retrieval.compressor import Compressor
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.retrieval.transforms import Hyde
from pydantic import BaseModel
from test_tasks import ANIMALS, CATS, DOGS, NS, ONE, TWO, ScriptedLLM, finish, make_retriever

ANSWER = ("Cats purr [re", "f_2] and [ref_9], ", "often [ref_1].")


@dataclass
class FlakyCache(DictCache):
    """A cache whose methods can be made to fail."""

    broken: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        super().__init__()

    def _check(self, method: str) -> None:
        if method in self.broken:
            raise BackendUnavailable("no connection", backend="redis")

    def version(self, namespace: str) -> str:
        self._check("version")
        return super().version(namespace)

    def get(self, namespace: str, kind: str, query: str) -> str | None:
        self._check("get")
        return super().get(namespace, kind, query)

    def put(self, namespace: str, kind: str, query: str, value: str, *, version: str) -> None:
        self._check("put")
        super().put(namespace, kind, query, value, version=version)


@pytest.fixture
def cache() -> FlakyCache:
    return FlakyCache()


def ask(
    cache: DictCache,
    llm: ScriptedLLM,
    task: Task = ONE,
    question: str = CATS,
    retriever: HybridRetriever | None = None,
) -> TaskRun:
    return run_task(
        task,
        NS,
        question,
        retriever=retriever or make_retriever(ANIMALS),
        llm=llm,
        cache=AnswerCache(cache, "tiny model"),
    )


def is_stored(cache: DictCache, task: Task = ONE, question: str = CATS) -> bool:
    """Ask again, and tell whether the model was left alone."""
    llm = ScriptedLLM("written again [ref_1]")
    finish(ask(cache, llm, task, question))
    return not llm.requests


@pytest.mark.parametrize(
    ("task", "question"),
    [
        (ONE, CATS),
        (TWO, f"{CATS} vs {DOGS}"),
        (replace(ONE, must_cite=False), CATS),
        (Task("retrieve", None), CATS),
    ],
)
def test_an_answer_from_the_cache_is_the_same_as_the_first(
    cache: FlakyCache, monkeypatch: pytest.MonkeyPatch, task: Task, question: str
) -> None:
    pieces = ANSWER if task.must_cite else ("Cats purr.",)
    first = ask(cache, ScriptedLLM(*pieces), task, question)
    answer = finish(first)
    assert answer.sources

    def no_search(*args: object) -> None:
        raise AssertionError("an answer from the cache needs no search")

    monkeypatch.setattr(HybridRetriever, "retrieve", no_search)
    llm = ScriptedLLM("not asked")
    again = ask(cache, llm, task, question)
    *parts, repeated = again.pieces

    assert again.pack == first.pack
    assert repeated == answer
    assert "".join(part.marker if isinstance(part, Citation) else str(part) for part in parts) == (
        answer.text
    )
    assert [part for part in parts if isinstance(part, Citation)] or not task.must_cite
    assert again.warnings == []
    assert llm.streams == []


def test_a_document_that_changes_while_the_answer_is_written_makes_it_old(
    cache: FlakyCache,
) -> None:
    started = ask(cache, ScriptedLLM(*ANSWER))
    next(started.pieces)
    cache.drop(NS)
    finish(started)
    assert not is_stored(cache)


def test_a_document_that_changes_during_the_search_makes_the_answer_old(
    cache: FlakyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    working = HybridRetriever.retrieve

    def retrieve(self: HybridRetriever, namespace: str, question: str) -> object:
        result = working(self, namespace, question)
        cache.drop(NS)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(HybridRetriever, "retrieve", retrieve)
        finish(ask(cache, ScriptedLLM(*ANSWER)))
    assert not is_stored(cache)


def test_a_cut_answer_is_not_stored(cache: FlakyCache) -> None:
    cut = ask(cache, ScriptedLLM(*ANSWER, BackendUnavailable("cut", backend="model")))
    with pytest.raises(BackendUnavailable, match="cut"):
        list(cut.pieces)
    assert not is_stored(cache)


def test_an_answer_closed_early_is_not_stored(cache: FlakyCache) -> None:
    left = ask(cache, ScriptedLLM(*ANSWER))
    next(left.pieces)
    left.pieces.close()
    assert not is_stored(cache)


def test_a_reader_who_stops_at_the_answer_has_it_stored(cache: FlakyCache) -> None:
    for piece in ask(cache, ScriptedLLM(*ANSWER)).pieces:
        if isinstance(piece, Answer):
            break
    assert is_stored(cache)


@pytest.mark.parametrize("text", ["", "Cats purr.", "Cats purr [ref_99]."])
def test_an_answer_without_sources_is_not_stored(cache: FlakyCache, text: str) -> None:
    assert finish(ask(cache, ScriptedLLM(text))).sources == []
    assert not is_stored(cache)


def test_an_answer_with_warnings_is_not_stored(
    cache: FlakyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    retriever = make_retriever(ANIMALS)

    def down(*args: object) -> None:
        raise BackendUnavailable("down", backend="reranker")

    with monkeypatch.context() as patch:
        patch.setattr(type(retriever.reranker), "rerank", down)
        started = ask(cache, ScriptedLLM(*ANSWER), retriever=retriever)
        assert finish(started).sources
    assert started.warnings == ["results are not reranked: reranker: down"]
    assert not is_stored(cache)


@pytest.mark.parametrize(
    ("method", "warning"),
    [
        ("version", "the cache is not used: redis: no connection"),
        ("get", "the cache is not used: redis: no connection"),
        ("put", "the answer is not stored: redis: no connection"),
    ],
)
def test_without_the_cache_the_task_goes_on_with_a_warning(
    cache: FlakyCache, method: str, warning: str
) -> None:
    expected = finish(ask(DictCache(), ScriptedLLM(*ANSWER)))
    cache.broken = {method}
    started = ask(cache, ScriptedLLM(*ANSWER))
    assert finish(started) == expected
    assert started.warnings == [warning]


def test_a_value_that_cannot_be_read_is_replaced(
    cache: FlakyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(DictCache, "get", lambda *args: '{"answer": "an older format"}')
        assert not is_stored(cache)
    assert is_stored(cache)


def test_a_cache_that_matches_similar_questions_does_not_mix_them(cache: FlakyCache) -> None:
    class Similar(DictCache):
        """Finds every question of the same kind."""

        def get(self, namespace: str, kind: str, query: str) -> str | None:
            return super().get(namespace, kind, "")

        def put(self, namespace: str, kind: str, query: str, value: str, *, version: str) -> None:
            super().put(namespace, kind, "", value, version=version)

    similar = Similar()
    same_search = replace(ONE, queries=lambda question: [CATS])
    finish(ask(similar, ScriptedLLM(*ANSWER), same_search, "Can cats purr?"))
    assert is_stored(similar, same_search, "Can cats purr?")
    assert not is_stored(similar, same_search, "Can't cats purr?")


# Every input of a task, and a way to change each of its parts.


class KeyFound(Exception):
    """Stops a task as soon as its key is known."""


class KeyCache(DictCache):
    def get(self, namespace: str, kind: str, query: str) -> str | None:
        raise KeyFound(namespace, kind, query)


def other(question: str) -> list[str]:
    return [question]


def changes(value: Any, path: str) -> Iterator[tuple[str, Any, bool]]:
    """Yield, for each part of a value, its path, a copy with it changed, and if it is opaque."""
    if is_dataclass(value) and not isinstance(value, type):
        for part in fields(value):
            for name, changed, opaque in changes(getattr(value, part.name), f"{path}.{part.name}"):
                yield name, replace(value, **{part.name: changed}), opaque
    elif isinstance(value, BaseModel):
        for part_name in type(value).model_fields:
            for name, changed, opaque in changes(getattr(value, part_name), f"{path}.{part_name}"):
                yield name, value.model_copy(update={part_name: changed}), opaque
    elif isinstance(value, bool):
        yield path, not value, False
    elif isinstance(value, int | float):
        yield path, value + 1, False
    elif isinstance(value, str):
        yield path, f"{value}?", False
    elif isinstance(value, tuple):
        yield path, (*value, "one more"), False
    elif value is None:
        yield path, 1, False
    else:
        yield path, other, True


def inputs() -> dict[str, Any]:
    llm = ScriptedLLM()
    return {
        "task": ONE,
        "namespace": NS,
        "question": CATS,
        "retriever": replace(
            make_retriever(ANIMALS),
            transform=Hyde(llm, "You are a vet."),
            compressor=Compressor(llm, WhitespaceTokenCounter()),
        ),
        "llm": llm,
        "cache": AnswerCache(KeyCache(), "tiny model"),
    }


def key(**arguments: Any) -> tuple[object, ...]:
    with pytest.raises(KeyFound) as found:
        run_task(**arguments)
    return found.value.args


def test_every_input_that_changes_the_answer_changes_the_key() -> None:
    # A new parameter of `run_task` belongs in `inputs`, and then its parts are checked too.
    assert inputs().keys() == inspect.signature(run_task).parameters.keys()

    original = key(**inputs())
    assert key(**inputs()) == original  # equal inputs, built again

    ignored = [
        path
        for name, value in inputs().items()
        for path, changed, _ in changes(value, name)
        if path != "cache.cache" and key(**{**inputs(), name: changed}) == original
    ]
    assert ignored == []


def test_the_parts_known_only_by_name_are_the_ones_that_setup_names() -> None:
    # The key does not see a change inside these. Add a new one to the text about
    # `AnswerCache.setup` before adding it here.
    opaque = {
        path
        for name, value in inputs().items()
        for path, _, is_opaque in changes(value, name)
        if is_opaque
    }
    assert opaque == {
        "llm",
        "task.queries",
        "cache.cache",
        "retriever.embedder",
        "retriever.vector_store",
        "retriever.lexical_index",
        "retriever.parent_store",
        "retriever.reranker",
        "retriever.evidence_builder.token_counter",
        "retriever.evidence_builder.make_anchor",
        "retriever.transform.llm",
        "retriever.compressor.llm",
        "retriever.compressor.token_counter",
    }


def test_the_searches_and_the_engine_version_change_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def task(query: str) -> Task:
        queries: Callable[[str], list[str]] = lambda question: [query]  # noqa: E731
        return replace(ONE, queries=queries)

    before = key(**{**inputs(), "task": task(CATS)})
    assert key(**{**inputs(), "task": task(CATS)}) == before
    assert key(**{**inputs(), "task": task(DOGS)}) != before

    monkeypatch.setattr(agentic_rag, "__version__", "99")
    assert key(**{**inputs(), "task": task(CATS)}) != before
