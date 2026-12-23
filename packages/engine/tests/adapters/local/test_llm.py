"""Runs on a real model, the GGUF file in TEST_LLM_MODEL. It must reason between think tags."""

import os
from collections.abc import Generator, Sequence
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from typing import Any

import pytest
from agentic_rag.errors import (
    AgenticRagError,
    BackendUnavailable,
    ConfigError,
    StructuredGenerationError,
)
from agentic_rag.testing.conformance import LLMConformance
from agentic_rag.types import GenerationOptions, Message

if "TEST_LLM_MODEL" not in os.environ:
    pytest.skip("TEST_LLM_MODEL is not set", allow_module_level=True)

import llama_cpp
from agentic_rag.adapters.local.llm import LlamaCppLLM

MODEL = Path(os.environ["TEST_LLM_MODEL"])
CAPITAL = [Message("user", "What is the capital of France? Answer with one word.")]
COUNT = [Message("user", "Write the numbers from 1 to 100, separated by commas.")]
NUMBER = {
    "type": "object",
    "properties": {"n": {"type": "integer", "minimum": 5}},
    "required": ["n"],
}


@pytest.fixture(scope="module")
def model() -> LlamaCppLLM:
    return LlamaCppLLM(MODEL, context_tokens=2048)


@pytest.fixture(scope="module")
def short_model() -> LlamaCppLLM:
    return LlamaCppLLM(MODEL, context_tokens=2048, max_output_tokens=8)


def fail_after(llm: LlamaCppLLM, calls: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make llama.cpp fail as it does when a batch does not fit in memory."""
    evaluate = llm._llama.eval
    left = [calls]

    def fail(tokens: Sequence[int]) -> None:
        if not left[0]:
            # A failed batch leaves its results behind, but is not counted as read.
            read = llm._llama.n_tokens
            evaluate([0])
            llm._llama.n_tokens = read
            raise RuntimeError("llama_decode returned -3")
        left[0] -= 1
        evaluate(tokens)

    monkeypatch.setattr(llm._llama, "eval", fail)


class TestLlamaCppLLM(LLMConformance):
    @pytest.fixture
    def llm(self, model: LlamaCppLLM) -> LlamaCppLLM:
        return model

    @pytest.fixture
    def disabled_llm(self) -> LlamaCppLLM:
        pytest.skip("the adapter cannot be built without a model")

    @pytest.fixture
    def unavailable_llm(self, model: LlamaCppLLM, monkeypatch: pytest.MonkeyPatch) -> LlamaCppLLM:
        fail_after(model, 0, monkeypatch)
        return model


@pytest.mark.parametrize("thinking", [True, False])
def test_the_model_reasons_only_when_asked_and_never_in_the_answer(
    model: LlamaCppLLM, thinking: bool
) -> None:
    options = GenerationOptions(temperature=0.0, thinking=thinking)
    assert ("<think>" in "".join(model._complete(CAPITAL, options))) == thinking
    answer = model.generate(CAPITAL, options)
    assert "Paris" in answer
    assert "think>" not in answer


def test_reasoning_opened_by_the_template_is_removed(
    model: LlamaCppLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = model._prompt
    monkeypatch.setattr(
        model, "_prompt", lambda *args, **options: prompt(*args, thinking=True) + "<think>\n"
    )
    answer = model.generate(CAPITAL)
    assert "Paris" in answer
    assert "think>" not in answer
    assert isinstance(model.generate_json(CAPITAL, LLMConformance.SCHEMA)["answer"], str)


def test_a_closed_stream_leaves_nothing_behind(model: LlamaCppLLM) -> None:
    stream = model.stream(COUNT)
    next(stream)
    assert model._lock.locked()
    # A web server may close the stream from another thread.
    closer = Thread(target=stream.close)
    closer.start()
    closer.join()
    assert not model._lock.locked()
    assert model.generate(CAPITAL).strip(" .") == "Paris"


def test_a_failure_in_the_middle_of_a_stream_leaves_nothing_behind(
    model: LlamaCppLLM,
) -> None:
    pieces = []
    with pytest.MonkeyPatch.context() as patch:
        fail_after(model, 5, patch)
        with pytest.raises(BackendUnavailable, match="llama_decode") as caught:
            for piece in model.stream(COUNT):
                pieces.append(piece)
        assert pieces
        assert isinstance(caught.value.__cause__, RuntimeError)

        patch.undo()
        fail_after(model, 1, patch)
        with pytest.raises(BackendUnavailable):
            model.generate(CAPITAL)
    assert model.generate(CAPITAL).strip(" .") == "Paris"


def test_a_conversation_longer_than_the_context_is_rejected(model: LlamaCppLLM) -> None:
    with pytest.raises(AgenticRagError, match="2048") as caught:
        model.generate([Message("user", "key " * 3000)])
    assert type(caught.value) is AgenticRagError
    assert model.generate(CAPITAL)


def test_an_answer_that_is_cut_short_is_an_error(short_model: LlamaCppLLM) -> None:
    pieces = []
    with pytest.raises(BackendUnavailable, match="cut short"):
        for piece in short_model.stream(COUNT):
            pieces.append(piece)
    assert pieces
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string", "minLength": 200}},
        "required": ["text"],
    }
    with pytest.raises(StructuredGenerationError, match="cut short") as caught:
        short_model.generate_json(COUNT, schema)
    assert caught.value.raw.startswith("{")
    assert caught.value.errors


def test_the_model_is_shown_its_errors(model: LlamaCppLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[list[Message]] = []
    answers = iter(["[]", '{"n": 4}', '{"n": 5}'])

    def complete(messages: Sequence[Message], *args: object) -> Generator[str, None, None]:
        asked.append(list(messages))
        yield next(answers)

    monkeypatch.setattr(model, "_complete", complete)
    assert model.generate_json(CAPITAL, NUMBER) == {"n": 5}
    assert [len(messages) for messages in asked] == [1, 3, 5]
    assert asked[2][3] == Message("assistant", '{"n": 4}')
    assert "$.n: 4 is less than the minimum of 5" in asked[2][4].content


def test_a_schema_that_cannot_be_used_is_rejected(model: LlamaCppLLM) -> None:
    with pytest.raises(ValueError, match="invalid JSON Schema"):
        model.generate_json(CAPITAL, {"type": "text"})
    remote = {"$ref": "https://example.com/schema.json"}
    # The grammar parser of llama.cpp refuses this many repetitions.
    too_long = {"type": "object", "properties": {"text": {"type": "string", "maxLength": 10**6}}}
    for schema in (remote, too_long):
        with pytest.raises(AgenticRagError, match="unsupported schema"):
            model.generate_json(CAPITAL, schema)


def test_messages_that_the_template_refuses_are_rejected(model: LlamaCppLLM) -> None:
    with pytest.raises(AgenticRagError, match="chat template") as caught:
        model.generate([])
    assert type(caught.value) is AgenticRagError


def test_a_model_that_cannot_be_used_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = tmp_path / "broken.gguf"
    with pytest.raises(ConfigError, match=r"broken\.gguf"):
        LlamaCppLLM(broken)
    broken.write_bytes(b"GGUF")
    with pytest.raises(BackendUnavailable):
        LlamaCppLLM(broken)
    without_template: Any = lambda *args, **options: SimpleNamespace(metadata={})  # noqa: E731
    monkeypatch.setattr(llama_cpp, "Llama", without_template)
    with pytest.raises(ConfigError, match="chat template"):
        LlamaCppLLM(broken)
