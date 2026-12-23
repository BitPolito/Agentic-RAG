"""Tasks run on the real retrieval with in-memory backends."""

from collections.abc import Generator, Sequence
from dataclasses import replace

import pytest
from agentic_rag.adapters.lexical.bm25 import BM25Index
from agentic_rag.adapters.memory import (
    HashEmbedder,
    InMemoryParentStore,
    InMemoryVectorStore,
    PassthroughReranker,
    WhitespaceTokenCounter,
)
from agentic_rag.agent.tasks import Answer, Task, TaskRun, run_task
from agentic_rag.config import EvidenceConfig, RetrievalConfig
from agentic_rag.errors import BackendUnavailable, IndexNotFound
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.generation.citations import Citation
from agentic_rag.generation.prompts import Prompt
from agentic_rag.generation.queued_llm import QueuedLLM
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.testing.conformance import make_chunk
from agentic_rag.types import Chunk, CitationAnchor, GenerationOptions, Message, ParentChunk

NS = "library"
CATS = "cats purr"
DOGS = "dogs bark"
COUNTER = WhitespaceTokenCounter()
PROMPT = Prompt("explain", "Cite [ref_N].", "$context\n\nQuestion: $question")
ONE = Task("explain", PROMPT)
TWO = Task("compare", PROMPT, queries=lambda question: question.split(" vs "))


class ScriptedLLM:
    """Writes the given pieces and records what happens. An error in the list is raised."""

    def __init__(self, *pieces: str | Exception) -> None:
        self.pieces = pieces
        self.requests: list[tuple[Sequence[Message], GenerationOptions]] = []
        self.released = False
        self.streams: list[Generator[str, None, None]] = []

    def stream(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> Generator[str, None, None]:
        # Kept, so that only an explicit close can release it.
        self.streams.append(self._write(messages, options))
        return self.streams[-1]

    def _write(
        self, messages: Sequence[Message], options: GenerationOptions
    ) -> Generator[str, None, None]:
        self.requests.append((messages, options))
        try:
            for piece in self.pieces:
                if isinstance(piece, Exception):
                    raise piece
                yield piece
        finally:
            self.released = True

    def generate(self, *args: object) -> str:
        raise NotImplementedError

    def generate_json(self, *args: object) -> dict[str, object]:
        raise NotImplementedError


def anchor(chunk: Chunk) -> CitationAnchor:
    return CitationAnchor(
        doc_id=chunk.doc_id,
        doc_name=chunk.doc_id,
        citation_label=chunk.id,
        chunk_id=chunk.id,
        kind=chunk.kind,
    )


def make_retriever(
    documents: dict[str, str], *, max_tokens: int = 2000, max_evidence: int = 6
) -> HybridRetriever:
    """Index every text as a document with one chunk, which is also its parent."""
    embedder = HashEmbedder()
    vectors, lexical, parents = InMemoryVectorStore(), BM25Index(), InMemoryParentStore()
    for name, text in documents.items():
        chunk = make_chunk(name, text, namespace=NS, doc_id=name)
        parent = ParentChunk(id=chunk.parent_id, doc_id=name, namespace=NS, text=text)
        vectors.replace(NS, name, [chunk], embedder.embed_passages([text]))
        lexical.replace(NS, name, [chunk])
        parents.replace(NS, name, [parent])
    config = EvidenceConfig(max_tokens=max_tokens, max_evidence=max_evidence)
    return HybridRetriever(
        embedder=embedder,
        vector_store=vectors,
        lexical_index=lexical,
        reranker=PassthroughReranker(),
        parent_store=parents,
        evidence_builder=EvidencePackBuilder(COUNTER, anchor, config),
        config=RetrievalConfig(top_k=3, mmr_lambda=1),
    )


ANIMALS = {
    "cat1": f"{CATS} {'softly ' * 40}",
    "cat2": f"{CATS} {'loudly ' * 30}",
    "cat3": f"{CATS} {'at night ' * 10}",
    "dog1": f"{DOGS} at strangers",
    "dog2": f"{DOGS} at the moon",
}


def run(
    task: Task, question: str, llm: ScriptedLLM, retriever: HybridRetriever | None = None
) -> TaskRun:
    return run_task(task, NS, question, retriever=retriever or make_retriever(ANIMALS), llm=llm)


def finish(run: TaskRun) -> Answer:
    *_, answer = run.pieces
    assert isinstance(answer, Answer)
    return answer


def found(run: TaskRun) -> set[str]:
    return {chunk.chunk_id[:3] for chunk in run.pack.chunks}


def break_search(monkeypatch: pytest.MonkeyPatch, *broken: str) -> None:
    """Make the whole retrieval fail for these queries."""
    working = HybridRetriever.retrieve

    def retrieve(self: HybridRetriever, namespace: str, question: str) -> object:
        if question in broken:
            raise BackendUnavailable(f"no answer for {question}", backend="store")
        return working(self, namespace, question)

    monkeypatch.setattr(HybridRetriever, "retrieve", retrieve)


def test_the_answer_comes_in_pieces_and_then_with_its_sources() -> None:
    llm = ScriptedLLM("Cats purr [re", "f_2], often ", "[ref_1].")
    task = Task("explain", PROMPT, options=GenerationOptions(thinking=True))
    started = run(task, CATS, llm)

    assert (started.pack.task, started.pack.query, started.warnings) == ("explain", CATS, [])
    assert llm.requests == []  # the model waits for the reader

    *pieces, answer = started.pieces
    first, second = started.pack.chunks[:2]
    text = "Cats purr [ref_2], often [ref_1]."
    assert pieces == [
        "Cats purr ",
        Citation(2, "[ref_2]"),
        ", often ",
        Citation(1, "[ref_1]"),
        ".",
    ]
    assert answer == Answer(text, sources=[second, first], unknown=[])
    assert llm.requests == [
        (
            PROMPT.render(context=started.pack.context_block(), question=CATS),
            GenerationOptions(thinking=True),
        )
    ]


def test_a_task_without_a_prompt_answers_with_the_passages() -> None:
    llm = ScriptedLLM("not asked")
    started = run(Task("retrieve", None), CATS, llm)
    context = started.pack.context_block()
    assert finish(started) == Answer(context, sources=started.pack.chunks, unknown=[])
    assert llm.streams == []


def test_a_citation_that_points_to_nothing_is_not_a_source() -> None:
    started = run(ONE, CATS, ScriptedLLM("Cats [ref_99] purr [ref_1] [ref_0]."))
    answer = finish(started)
    assert answer.sources == started.pack.chunks[:1]
    assert answer.unknown == [99, 0]


@pytest.mark.parametrize("text", ["Cats purr.", "Cats purr [ref_99]."])
def test_an_answer_without_valid_citations_has_sources_only_if_it_need_not_cite(text: str) -> None:
    assert finish(run(ONE, CATS, ScriptedLLM(text))).sources == []

    summary = run(replace(ONE, must_cite=False), CATS, ScriptedLLM(text))
    assert finish(summary).sources == summary.pack.chunks


def test_an_empty_answer_has_no_sources() -> None:
    task = replace(ONE, must_cite=False)
    assert finish(run(task, CATS, ScriptedLLM())) == Answer("", [], [])


@pytest.mark.parametrize("task", [ONE, TWO, Task("retrieve", None)])
def test_without_evidence_the_model_is_not_asked(task: Task) -> None:
    llm = ScriptedLLM("Cats purr, as everybody knows.")
    retriever = make_retriever({"cat1": CATS})
    retriever.vector_store.delete(NS, "cat1")
    retriever.lexical_index.delete(NS, "cat1")

    started = run(task, CATS, llm, retriever)

    assert started.pack.chunks == []
    assert started.warnings == [f"no evidence for {CATS!r}"]
    assert list(started.pieces) == [Answer("", [], [])]
    assert llm.streams == []


def test_an_unknown_namespace_is_an_error() -> None:
    with pytest.raises(IndexNotFound):
        run_task(TWO, "nowhere", "a vs b", retriever=make_retriever(ANIMALS), llm=ScriptedLLM())


def test_two_searches_share_the_budget_and_both_keep_their_evidence() -> None:
    question = f"{CATS} vs {DOGS}"
    # From the least that holds one long passage about cats for each half.
    for max_tokens in range(87, 200):
        for max_evidence in range(2, 7):
            retriever = make_retriever(ANIMALS, max_tokens=max_tokens, max_evidence=max_evidence)
            pack = run(TWO, question, ScriptedLLM(), retriever).pack
            assert {"cat", "dog"} <= {chunk.chunk_id[:3] for chunk in pack.chunks}
            assert len(pack.chunks) <= max_evidence
            assert pack.total_tokens_estimate == COUNTER.count(pack.context_block()) <= max_tokens


def test_what_separates_the_two_halves_counts_too() -> None:
    texts = {"cat1": "cats purr", "cat2": "cats purr all day long"}
    texts |= {"dog1": "dogs bark", "dog2": "dogs bark all day long"}
    # Each pair takes 10 tokens, so 20 leaves no room for the separator between them.
    for max_tokens, fits in ((20, 2), (21, 4)):
        retriever = make_retriever(texts, max_tokens=max_tokens)
        pack = run(TWO, "cats purr vs dogs bark", ScriptedLLM(), retriever).pack
        assert len(pack.chunks) == fits
        assert pack.total_tokens_estimate <= max_tokens


def test_the_best_chunks_of_both_searches_come_first() -> None:
    retriever = make_retriever(ANIMALS)
    pack = run(TWO, f"{CATS} vs {DOGS}", ScriptedLLM(), retriever).pack

    best = [retriever.retrieve(NS, query).pack.chunks[0].chunk_id for query in (CATS, DOGS)]
    assert [chunk.chunk_id for chunk in pack.chunks[:2]] == best
    assert pack.query == f"{CATS} vs {DOGS}"
    assert pack.sources == [chunk.anchor.doc_name for chunk in pack.chunks]
    assert len(pack.ordering) == len(pack.deduped_passages) == len(pack.chunks)


def test_evidence_found_by_both_searches_is_there_once() -> None:
    retriever = make_retriever({"both": "cats and dogs sleep"})
    pack = run(TWO, "cats vs dogs", ScriptedLLM(), retriever).pack
    assert [chunk.chunk_id for chunk in pack.chunks] == ["both"]
    assert pack.context_block() == "[ref_1] cats and dogs sleep"


def test_if_one_search_fails_the_answer_goes_on_with_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for broken, left in ((CATS, DOGS), (DOGS, CATS)):
        with monkeypatch.context() as patch:
            break_search(patch, broken)
            started = run(TWO, f"{CATS} vs {DOGS}", ScriptedLLM("Yes [ref_1]."))
        assert left[:3] in found(started)
        assert started.warnings == [f"no evidence for {broken!r}: store: no answer for {broken}"]
        assert finish(started).sources == started.pack.chunks[:1]


def test_if_no_search_gives_evidence_and_one_failed_the_failure_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    question = f"{CATS} vs {DOGS}"
    with monkeypatch.context() as patch:
        break_search(patch, CATS, DOGS)
        with pytest.raises(BackendUnavailable, match=f"no answer for {CATS}"):
            run(TWO, question, ScriptedLLM())

    empty = make_retriever({"cat1": CATS}, max_tokens=1)
    break_search(monkeypatch, DOGS)
    with pytest.raises(BackendUnavailable, match=f"no answer for {DOGS}"):
        run(TWO, question, ScriptedLLM(), empty)


def test_the_same_warning_of_two_searches_is_given_once() -> None:
    retriever = replace(make_retriever(ANIMALS), warnings=["no reranker"])
    assert run(TWO, f"{CATS} vs {DOGS}", ScriptedLLM(), retriever).warnings == ["no reranker"]


def test_a_reader_who_leaves_releases_the_model() -> None:
    llm = ScriptedLLM("one ", "two ", "three")
    queue = QueuedLLM(llm)
    left = run_task(ONE, NS, CATS, retriever=make_retriever(ANIMALS), llm=queue)
    assert next(left.pieces) == "one "
    left.pieces.close()

    assert llm.released
    # The next one in the queue would wait forever otherwise.
    following = run_task(ONE, NS, CATS, retriever=make_retriever(ANIMALS), llm=queue)
    assert finish(following).text == "one two three"


def test_closing_releases_a_model_that_something_else_still_holds() -> None:
    llm = ScriptedLLM("one ", "two ")
    left = run(ONE, CATS, llm)
    next(left.pieces)
    left.pieces.close()
    assert llm.released


def test_an_answer_that_is_never_read_does_not_ask_the_model() -> None:
    llm = ScriptedLLM("one")
    run(ONE, CATS, llm).pieces.close()
    assert llm.requests == []


def test_an_answer_that_is_cut_never_looks_complete() -> None:
    llm = ScriptedLLM("Cats purr [ref_1]", BackendUnavailable("cut", backend="model"))
    read = []
    with pytest.raises(BackendUnavailable, match="cut"):
        for piece in run(ONE, CATS, llm).pieces:
            read.append(piece)
    assert read == ["Cats purr ", Citation(1, "[ref_1]")]
