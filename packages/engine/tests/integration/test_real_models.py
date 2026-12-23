"""The whole engine on real models: files, search, and an answer whose citations are checked.

The LLM is small, so the tests check facts and structure, not wording. Its seed is fixed: the
same prompt gives the same answer.
"""

import importlib
import os
from dataclasses import replace
from pathlib import Path

import pytest
from agentic_rag.adapters.memory import DictCache
from agentic_rag.agent.answer_cache import AnswerCache
from agentic_rag.agent.tasks import Answer, Task, TaskRun, run_task
from agentic_rag.generation.citations import Citation
from agentic_rag.generation.prompts import Prompt
from agentic_rag.retrieval.compressor import Compressor
from test_files_to_citations import Engine, write_files

if not {"TEST_EMBEDDING_MODEL", "TEST_LLM_MODEL"} <= os.environ.keys():
    pytest.skip("the models are not set", allow_module_level=True)

from agentic_rag.adapters.local.embedder import SentenceTransformerEmbedder
from agentic_rag.adapters.local.llm import LlamaCppLLM

QUESTION = "How often does difficulty change?"
ANSWER = Task(
    "answer",
    Prompt(
        "answer",
        "Answer the question in one sentence, using only the passages, and cite the passage you "
        "used as [ref_N]. If the passages do not contain the answer, reply only: Not covered.",
        "$context\n\nQuestion: $question",
    ),
)


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(os.environ["TEST_EMBEDDING_MODEL"])


@pytest.fixture(scope="module")
def llm() -> LlamaCppLLM:
    return LlamaCppLLM(
        Path(os.environ["TEST_LLM_MODEL"]), context_tokens=4096, max_output_tokens=1024
    )


@pytest.fixture(scope="module")
def engine(
    embedder: SentenceTransformerEmbedder, tmp_path_factory: pytest.TempPathFactory
) -> Engine:
    folder = tmp_path_factory.mktemp("engine")
    engine = Engine(folder, embedder, embedder)
    for path in write_files(folder):
        engine.pipeline.ingest(path, "course", path.name)
    return engine


def finish(run: TaskRun) -> Answer:
    *_, answer = run.pieces
    assert isinstance(answer, Answer)
    assert run.warnings == []
    return answer


def places(answer: Answer) -> list[tuple[str, str | None, int | None, int | None]]:
    anchors = [source.anchor for source in answer.sources]
    return [(a.doc_id, a.section, a.page, a.slide) for a in anchors]


@pytest.mark.parametrize(
    ("question", "place", "fact"),
    [
        ("Who gets the fee?", ("mining.pptx", "Fees", None, 2), "miner"),
        (QUESTION, ("blocks.pdf", None, 2, None), "two weeks"),
        (
            "Di chi è la proprietà della chiave?",
            ("chiavi.docx", "Portafogli", None, None),
            "chi firma",
        ),
    ],
)
def test_the_answer_cites_the_place_in_the_file(
    engine: Engine, llm: LlamaCppLLM, question: str, place: tuple[object, ...], fact: str
) -> None:
    answer = finish(run_task(ANSWER, "course", question, retriever=engine.retriever, llm=llm))

    assert places(answer) == [place]
    assert answer.unknown == []
    assert fact in answer.text


def test_the_model_finds_the_passage_that_uses_other_words(
    engine: Engine, llm: LlamaCppLLM
) -> None:
    question = "After how many days is the puzzle made harder or easier?"
    run = run_task(ANSWER, "course", question, retriever=engine.retriever, llm=llm)
    answer = finish(run)

    assert places(answer) == [("blocks.pdf", None, 2, None)]
    # By meaning it is the best passage, and not the first one that the model reads.
    assert max(run.pack.chunks, key=lambda chunk: chunk.score) == answer.sources[0]
    assert run.pack.chunks[0] != answer.sources[0]


@pytest.mark.parametrize("question", ["What is the capital of France?", "How do I bake bread?"])
def test_a_question_that_the_files_do_not_answer_has_no_sources(
    engine: Engine, llm: LlamaCppLLM, question: str
) -> None:
    run = run_task(ANSWER, "course", question, retriever=engine.retriever, llm=llm)
    answer = finish(run)

    assert run.pack.chunks  # the search always finds something, so it is the model that refuses
    assert "not covered" in answer.text.lower()
    assert answer.sources == []
    assert answer.unknown == []


def test_the_second_answer_comes_from_the_cache(
    engine: Engine, llm: LlamaCppLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = AnswerCache(DictCache(), "test models")
    first = run_task(ANSWER, "course", QUESTION, retriever=engine.retriever, llm=llm, cache=cache)
    written = finish(first)
    monkeypatch.setattr(LlamaCppLLM, "stream", None)
    second = run_task(ANSWER, "course", QUESTION, retriever=engine.retriever, llm=llm, cache=cache)

    assert finish(second) == written
    assert second.pack == first.pack


def test_a_reader_can_stop_and_the_next_answer_is_the_same(
    engine: Engine, llm: LlamaCppLLM
) -> None:
    def start() -> TaskRun:
        return run_task(ANSWER, "course", QUESTION, retriever=engine.retriever, llm=llm)

    *pieces, answer = start().pieces
    stopped = start()
    assert next(stopped.pieces) == pieces[0]
    stopped.pieces.close()

    # The model writes a marker in several pieces, and the reader gets it whole.
    assert [piece.number for piece in pieces if isinstance(piece, Citation)] == [1]
    assert len(pieces) > 3
    assert [*start().pieces] == [*pieces, answer]


def test_an_answer_from_shortened_evidence_cites_the_same_place(
    engine: Engine, embedder: SentenceTransformerEmbedder, llm: LlamaCppLLM
) -> None:
    whole = engine.retriever.retrieve("course", QUESTION).pack
    # The model chooses the sentences to keep as JSON.
    retriever = replace(engine.retriever, compressor=Compressor(llm, embedder))
    run = run_task(ANSWER, "course", QUESTION, retriever=retriever, llm=llm)

    assert places(finish(run)) == [("blocks.pdf", None, 2, None)]
    assert run.pack.total_tokens_estimate < whole.total_tokens_estimate


def test_the_oral_exam_of_academy_runs_as_it_is(
    engine: Engine, llm: LlamaCppLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(Path(__file__).parents[4])
    oral = importlib.import_module("examples.academy_tasks.tasks").TASKS["oral"]
    answer = finish(run_task(oral, "course", QUESTION, retriever=engine.retriever, llm=llm))

    assert ("blocks.pdf", None, 2, None) in places(answer)
    assert answer.unknown == []
    assert "two weeks" in answer.text
    for label in ("Q1:", "Q2:", "Q3:"):
        assert answer.text.count(label) == 1
    assert answer.text.count("Model answer:") == answer.text.count("Follow-up:") == 3
