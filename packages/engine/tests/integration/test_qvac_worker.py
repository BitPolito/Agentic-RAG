"""The engine on a running QVAC worker with real models, at the address in TEST_QVAC_URL.

TEST_QVAC_TOKENIZER is the tokenizer of its embedding model.
"""

import os
from collections.abc import Sequence
from pathlib import Path

import pytest
from agentic_rag.agent.tasks import Answer, Task, run_task
from agentic_rag.generation.prompts import Prompt
from agentic_rag.testing.conformance import (
    EmbedderConformance,
    LLMConformance,
    TokenCounterConformance,
)
from test_files_to_citations import Engine, write_files

if not {"TEST_QVAC_URL", "TEST_QVAC_TOKENIZER"} <= os.environ.keys():
    pytest.skip("the worker is not set", allow_module_level=True)

from agentic_rag.adapters.qvac.embedder import QvacEmbedder
from agentic_rag.adapters.qvac.llm import QvacLLM

URL = os.environ["TEST_QVAC_URL"]


@pytest.fixture(scope="module")
def shared_embedder() -> QvacEmbedder:
    return QvacEmbedder(URL, os.environ["TEST_QVAC_TOKENIZER"])


class TestQvacEmbedder(EmbedderConformance):
    @pytest.fixture
    def embedder(self, shared_embedder: QvacEmbedder) -> QvacEmbedder:
        return shared_embedder

    def assert_close(self, left: Sequence[float], right: Sequence[float]) -> None:
        # The model of the tests has 8 bits, so a batch changes more digits.
        assert left == pytest.approx(right, abs=5e-3)


class TestQvacTokenCounter(TokenCounterConformance):
    @pytest.fixture
    def counter(self, shared_embedder: QvacEmbedder) -> QvacEmbedder:
        return shared_embedder


class TestQvacLLM(LLMConformance):
    @pytest.fixture
    def llm(self) -> QvacLLM:
        # The length of the reasoning changes with the processor, also at temperature 0.
        return QvacLLM(URL, max_output_tokens=4096)

    @pytest.fixture
    def disabled_llm(self) -> QvacLLM:
        pytest.skip("the worker runs with a language model")

    @pytest.fixture
    def unavailable_llm(self) -> QvacLLM:
        return QvacLLM("http://127.0.0.1:9")


@pytest.mark.parametrize(
    "piece", ["key ", "perché ", "x_1**2 # ", "比特币", "🙂 ", "[SEP] ", "UTXO "]
)
def test_the_worker_counts_the_same_tokens(
    shared_embedder: QvacEmbedder, monkeypatch: pytest.MonkeyPatch, piece: str
) -> None:
    limit = shared_embedder.max_tokens
    text = piece
    while shared_embedder.count(text + piece) <= limit - 2:
        text += piece
    text += " a" * (limit - shared_embedder.count(text))
    assert shared_embedder.count(text) == limit
    assert shared_embedder.embed_query(text)

    monkeypatch.setattr(shared_embedder, "_limits", {"max_tokens": limit + 1})
    with pytest.raises(ValueError, match="text_too_long"):
        shared_embedder.embed_query(text + " a")


def test_from_files_to_an_answer_with_its_source(
    shared_embedder: QvacEmbedder, tmp_path: Path
) -> None:
    engine = Engine(tmp_path, shared_embedder, shared_embedder)
    for path in write_files(tmp_path):
        engine.pipeline.ingest(path, "course", path.name)
    task = Task(
        "answer",
        Prompt(
            "answer",
            "Answer the question in one sentence, using only the passages, and cite the passage "
            "you used as [ref_N].",
            "$context\n\nQuestion: $question",
        ),
    )
    question = "How often does difficulty change?"
    llm = QvacLLM(URL, max_output_tokens=512)
    run = run_task(task, "course", question, retriever=engine.retriever, llm=llm)
    *_, answer = run.pieces

    assert isinstance(answer, Answer)
    assert run.warnings == []
    assert answer.unknown == []
    assert "two weeks" in answer.text
    assert [(s.anchor.doc_id, s.anchor.page) for s in answer.sources] == [("blocks.pdf", 2)]
