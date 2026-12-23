"""Tasks as data, and the one function that runs them (ADR-0007)."""

from collections.abc import Callable, Generator, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
from itertools import zip_longest

from pydantic import ValidationError

from agentic_rag.agent.answer_cache import AnswerCache, StoredAnswer, answer_kind
from agentic_rag.errors import BackendUnavailable
from agentic_rag.generation.citations import (
    Citation,
    NoEvidence,
    check_citations,
    format_context,
    parse_citations,
)
from agentic_rag.generation.prompts import Prompt
from agentic_rag.ports import LLM
from agentic_rag.retrieval.hybrid import HybridRetriever, RetrievalResult
from agentic_rag.types import (
    EvidenceChunk,
    EvidencePack,
    GenerationOptions,
    Message,
    Namespace,
)

_SEPARATOR = "\n\n---\n\n"  # what `EvidencePack.context_block` puts between two passages


@dataclass(frozen=True)
class Task:
    """A request made of search and generation. A task with other steps is a function.

    Attributes:
        name: Written in the `task` field of the evidence pack.
        prompt: Its template uses `$context` and `$question`. None means that the passages are
            the answer, and no model is asked.
        queries: Returns what to search for a question, one text or more.
        options: Settings of the generation.
        must_cite: Whether an answer without citations has no sources. If False, its sources
            are all the evidence.
    """

    name: str
    prompt: Prompt | None
    queries: Callable[[str], Sequence[str]] = lambda question: [question]
    options: GenerationOptions = GenerationOptions()
    must_cite: bool = True


@dataclass(frozen=True)
class Answer:
    """A complete answer.

    Attributes:
        sources: Chunks to show as its sources. Without any, do not present it as sourced.
        unknown: Numbers cited that are not in the pack.
    """

    text: str
    sources: list[EvidenceChunk]
    unknown: list[int]


@dataclass(frozen=True)
class TaskRun:
    """The evidence for a question, and the answer that is about to be written.

    Attributes:
        pack: The evidence. `[ref_N]` in the answer is its N-th chunk.
        warnings: What went wrong while looking for the evidence. One more can come just before
            the `Answer`, if it could not be stored in the cache.
        pieces: The answer as it is written, then an `Answer`, which comes only if the answer is
            complete. The model starts when the first piece is read, and its errors are raised
            here. Close it to stop before the end.
    """

    pack: EvidencePack
    warnings: list[str]
    pieces: Generator[str | Citation | Answer, None, None]


def run_task(
    task: Task,
    namespace: Namespace,
    question: str,
    *,
    retriever: HybridRetriever,
    llm: LLM,
    cache: AnswerCache | None = None,
) -> TaskRun:
    """Search the evidence for a question and prepare its answer.

    Without evidence the model is not asked, and the answer is empty.

    An answer from the cache has the evidence, the sources and the citations it had when it was
    written. Only a complete answer with sources and without warnings is stored. If the cache is
    unavailable, the task goes on without it, with a warning.

    Raises:
        BackendUnavailable: If a search failed and the others found nothing.
        IndexNotFound: If the namespace is not indexed.
    """
    searches = task.queries(question)
    warnings: list[str] = []
    store = None
    if cache:
        # The question too: a cache may match similar questions, which can have other answers.
        kind = answer_kind(task.name, cache.setup, question, searches, task, retriever, llm)
        try:
            version = cache.cache.version(namespace)
            stored = _read(cache.cache.get(namespace, kind, question))
        except BackendUnavailable as error:
            warnings.append(f"the cache is not used: {error.backend}: {error}")
        else:
            if stored:
                pieces = _write(task, stored.pack, stored.text, None, llm, warnings, None)
                return TaskRun(stored.pack, warnings, pieces)
            store = partial(cache.cache.put, namespace, kind, question, version=version)

    found = _search(searches, namespace, retriever)
    warnings.extend(found.warnings)
    pack = found.pack.model_copy(update={"query": question, "task": task.name})
    messages = None
    try:
        context = format_context(pack)
    except NoEvidence:
        context = ""
    else:
        if task.prompt:
            messages = task.prompt.render(context=context, question=question)
    return TaskRun(pack, warnings, _write(task, pack, context, messages, llm, warnings, store))


def _read(value: str | None) -> StoredAnswer | None:
    try:
        return StoredAnswer.model_validate_json(value) if value else None
    except ValidationError:  # written by another version of the engine
        return None


def _write(
    task: Task,
    pack: EvidencePack,
    ready: str,
    messages: list[Message] | None,
    llm: LLM,
    warnings: list[str],
    store: Callable[[str], None] | None,
) -> Generator[str | Citation | Answer, None, None]:
    """Yield the answer of the model, or the text that is ready if there are no messages."""
    written = llm.stream(messages, task.options) if messages else (text for text in [ready])
    text = ""
    with closing(written):
        for piece in parse_citations(written):
            text += piece if isinstance(piece, str) else piece.marker
            yield piece
    checked = check_citations(text, pack)
    sources = checked.cited
    if not sources and not task.must_cite and text.strip():
        sources = pack.chunks
    # Before the last piece, because a reader may stop there.
    if store and sources and not warnings:
        try:
            store(StoredAnswer(text=text, pack=pack).model_dump_json())
        except BackendUnavailable as error:
            warnings.append(f"the answer is not stored: {error.backend}: {error}")
    yield Answer(text, sources, checked.unknown)


def _search(
    queries: Sequence[str], namespace: Namespace, retriever: HybridRetriever
) -> RetrievalResult:
    """Run every search with an equal share of the budget, and join what they find.

    With a common budget, one long passage about the first query could leave no room for the
    second. The cost is that a share which is not used is lost.
    """
    builder = retriever.evidence_builder
    separators = (len(queries) - 1) * builder.token_counter.count(_SEPARATOR)
    share = {
        "max_tokens": (builder.config.max_tokens - separators) // len(queries),
        "max_evidence": max(1, builder.config.max_evidence // len(queries)),
    }
    retriever = replace(
        retriever, evidence_builder=replace(builder, config=builder.config.model_copy(update=share))
    )

    packs: list[EvidencePack] = []
    warnings: list[str] = []
    failure: BackendUnavailable | None = None
    for query in queries:
        try:
            result = retriever.retrieve(namespace, query)
        except BackendUnavailable as error:
            warnings.append(f"no evidence for {query!r}: {error.backend}: {error}")
            failure = failure or error
            continue
        warnings.extend(result.warnings)
        packs.append(result.pack)
        if not result.pack.chunks:
            warnings.append(f"no evidence for {query!r}")
    pack = _join(packs)
    # "Nothing found" would be wrong if part of the search did not run.
    if failure and not pack.chunks:
        raise failure
    tokens = builder.token_counter.count(pack.context_block())
    pack = pack.model_copy(update={"total_tokens_estimate": tokens})
    return RetrievalResult(pack, list(dict.fromkeys(warnings)))


def _join(packs: Sequence[EvidencePack]) -> EvidencePack:
    """Take one chunk from each pack in turn. A chunk or passage found twice is kept once.

    Each number in `ordering` is the position the chunk had in its own search.
    """
    chunks: dict[str, EvidenceChunk] = {}
    passages: list[str] = []
    ordering: list[int] = []
    ranked = [zip(p.chunks, p.deduped_passages, p.ordering, strict=True) for p in packs]
    for entry in (entry for row in zip_longest(*ranked) for entry in row if entry):
        chunk, passage, position = entry
        if chunk.chunk_id not in chunks and passage not in passages:
            chunks[chunk.chunk_id] = chunk
            passages.append(passage)
            ordering.append(position)
    return EvidencePack(
        query="",
        chunks=list(chunks.values()),
        total_candidates=sum(pack.total_candidates for pack in packs),
        ordering=ordering,
        deduped_passages=passages,
        truncated=any(pack.truncated for pack in packs),
        sources=list(dict.fromkeys(chunk.anchor.doc_name for chunk in chunks.values())),
    )
