import time
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

import pytest
from agentic_rag.adapters.qvac.llm import QvacLLM
from agentic_rag.errors import (
    AgenticRagError,
    BackendUnavailable,
    LlmDisabled,
    StructuredGenerationError,
)
from agentic_rag.testing.conformance import LLMConformance
from agentic_rag.types import GenerationOptions, Message

HELLO = [Message("system", "Be brief."), Message("user", "Hi")]
AGE = {
    "type": "object",
    "properties": {"age": {"type": "number", "minimum": 5}},
    "required": ["age"],
}


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def failed(code: str) -> dict[str, Any]:
    return {"type": "error", "error": {"code": code, "message": f"about {code}"}}


DONE = {"type": "done", "stop_reason": "complete"}
CUT = {"type": "done", "stop_reason": "length"}


def like_the_real_one(body: dict[str, Any]) -> list[dict[str, Any]]:
    if "schema" not in body:
        return [{"type": "wait"}, text("An "), text("answer"), DONE]
    if body["schema"]["properties"]["answer"].get("maximum") == 0:
        return [text('{"answer": '), failed("schema_dead_end")]
    return [text('{"answer": '), text('"x"}'), DONE]


@pytest.fixture
def llm(worker: Any) -> QvacLLM:
    return QvacLLM(worker.url)


class TestQvacLLM(LLMConformance):
    @pytest.fixture
    def llm(self, worker: Any) -> QvacLLM:
        worker.generate = like_the_real_one
        return QvacLLM(worker.url)

    @pytest.fixture
    def disabled_llm(self, worker: Any) -> QvacLLM:
        worker.refusal = (503, "llm_disabled")
        return QvacLLM(worker.url)

    @pytest.fixture
    def unavailable_llm(self, stopped_url: str) -> QvacLLM:
        return QvacLLM(stopped_url)


def test_the_request_carries_the_options(worker: Any) -> None:
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    QvacLLM(worker.url).generate(HELLO)
    QvacLLM(worker.url, seed=7, max_output_tokens=9).generate(
        HELLO, GenerationOptions(temperature=0.0, thinking=True)
    )
    assert [body for _, body in worker.requests] == [
        {"messages": messages, "thinking": False, "seed": 0},
        {
            "messages": messages,
            "thinking": True,
            "seed": 7,
            "temperature": 0.0,
            "max_output_tokens": 9,
        },
    ]


def test_every_character_of_the_answer_arrives(llm: QvacLLM, worker: Any) -> None:
    odd = "a\u2028b\u0085c\x0b\r\nd 🙂 è"
    worker.generate = lambda body: [text(odd), DONE]
    assert llm.generate(HELLO) == odd


def test_closing_a_stream_closes_the_connection(llm: QvacLLM, worker: Any) -> None:
    def endless(body: dict[str, Any]) -> Iterator[dict[str, Any]]:
        while True:
            yield text("word " * 1000)

    worker.generate = endless
    stream = llm.stream(HELLO)
    next(stream)
    stream.close()
    for _ in range(100):
        if worker.connections_closed:
            return
        time.sleep(0.02)
    pytest.fail("the worker still writes")


@pytest.mark.parametrize(
    ("events", "message"),
    [
        ([text("half")], "interrupted"),
        ([text("half"), CUT], "cut short"),
        ([text("half"), failed("model_stalled")], "model_stalled"),
        ([text("half"), failed("internal")], "internal"),
    ],
)
def test_an_answer_that_is_not_complete_is_an_outage(
    llm: QvacLLM, worker: Any, events: list[dict[str, Any]], message: str
) -> None:
    worker.generate = lambda body: events
    pieces = []
    with pytest.raises(BackendUnavailable, match=message):
        for piece in llm.stream(HELLO):
            pieces.append(piece)
    assert pieces == ["half"]


@pytest.mark.parametrize("code", ["context_overflow", "unsupported_schema"])
def test_a_request_that_can_never_work_is_not_an_outage(
    llm: QvacLLM, worker: Any, code: str
) -> None:
    worker.generate = lambda body: [failed(code)]
    for call in (llm.generate, lambda messages: llm.generate_json(messages, AGE)):
        with pytest.raises(AgenticRagError, match=code) as caught:
            call(HELLO)
        assert type(caught.value) is AgenticRagError


def test_a_silent_worker_is_an_outage(worker: Any) -> None:
    def silent(body: dict[str, Any]) -> Iterator[dict[str, Any]]:
        yield text("half")
        time.sleep(0.5)
        yield DONE

    worker.generate = silent
    with pytest.raises(BackendUnavailable):
        QvacLLM(worker.url, silence_seconds=0.1).generate(HELLO)
    assert QvacLLM(worker.url, silence_seconds=5).generate(HELLO) == "half"


def test_rules_that_the_grammar_ignores_are_corrected(llm: QvacLLM, worker: Any) -> None:
    answers = iter(['{"age": 1}', '{"age": 7}'])
    worker.generate = lambda body: [text(next(answers)), DONE]
    assert llm.generate_json(HELLO, AGE) == {"age": 7}
    first, second = (body["messages"] for _, body in worker.requests)
    assert second[: len(first)] == first
    assert second[-2] == {"role": "assistant", "content": '{"age": 1}'}
    assert "$.age: 1 is less than the minimum of 5" in second[-1]["content"]
    assert worker.requests[0][1]["schema"] == AGE


@pytest.mark.parametrize(
    ("events", "raw", "requests"),
    [
        ([text('{"age": 1}'), DONE], '{"age": 1}', 3),
        ([text("[7]"), DONE], "[7]", 3),
        ([text("sorry"), DONE], "sorry", 3),
        ([text('{"age'), CUT], '{"age', 1),
        ([text('{"age": '), failed("schema_dead_end")], '{"age": ', 1),
    ],
)
def test_json_that_stays_invalid(
    llm: QvacLLM, worker: Any, events: list[dict[str, Any]], raw: str, requests: int
) -> None:
    worker.generate = lambda body: events
    with pytest.raises(StructuredGenerationError) as caught:
        llm.generate_json(HELLO, AGE)
    assert caught.value.raw == raw
    assert caught.value.errors
    assert len(worker.requests) == requests


def test_an_outage_during_json_is_an_outage(llm: QvacLLM, worker: Any) -> None:
    worker.generate = lambda body: [text('{"age'), failed("internal")]
    with pytest.raises(BackendUnavailable):
        llm.generate_json(HELLO, AGE)


def test_an_invalid_schema_is_never_sent(llm: QvacLLM, worker: Any) -> None:
    with pytest.raises(ValueError, match="invalid JSON Schema"):
        llm.generate_json(HELLO, {"type": "banana"})
    assert worker.requests == []


def test_a_disabled_model_is_not_an_outage(llm: QvacLLM, worker: Any) -> None:
    worker.refusal = (503, "llm_disabled")
    with pytest.raises(LlmDisabled, match="llm_disabled"):
        llm.generate(HELLO)


def test_a_schema_that_is_not_json_is_not_an_outage(llm: QvacLLM, worker: Any) -> None:
    schema = {"type": "object", "properties": {"age": {"minimum": Decimal(5)}}}
    with pytest.raises(AgenticRagError, match="JSON") as caught:
        llm.generate_json(HELLO, schema)
    assert type(caught.value) is AgenticRagError
    assert worker.requests == []


def test_a_broken_reference_in_a_schema(llm: QvacLLM, worker: Any) -> None:
    worker.generate = lambda body: [text("{}"), DONE]
    with pytest.raises(ValueError, match="invalid JSON Schema"):
        llm.generate_json(HELLO, {"$ref": "#/definitions/no"})


def test_an_answer_that_is_not_an_object(llm: QvacLLM, worker: Any) -> None:
    worker.generate = lambda body: [text("[7]"), DONE]
    with pytest.raises(StructuredGenerationError) as caught:
        llm.generate_json(HELLO, {})
    assert caught.value.errors == ("$: the answer is not an object",)


def test_a_correction_without_room_keeps_the_errors_of_the_last_answer(
    llm: QvacLLM, worker: Any
) -> None:
    answers = iter([[text('{"age": 1}'), DONE], [failed("context_overflow")]])
    worker.generate = lambda body: next(answers)
    with pytest.raises(StructuredGenerationError) as caught:
        llm.generate_json(HELLO, AGE)
    assert caught.value.raw == '{"age": 1}'
    assert caught.value.errors == ("$.age: 1 is less than the minimum of 5",)


def test_any_text_can_be_sent(llm: QvacLLM, worker: Any) -> None:
    llm.generate([Message("user", "half of a character: \ud83d")])
    assert worker.requests[0][1]["messages"][0]["content"].endswith("\ud83d")


def test_many_open_streams_do_not_block_another_one(worker: Any) -> None:
    llm = QvacLLM(worker.url, silence_seconds=5)
    streams = [llm.stream(HELLO) for _ in range(101)]
    assert {next(stream) for stream in streams} == {"An "}
    for stream in streams:
        stream.close()
