import signal
import threading
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TypeVar

import pytest
from agentic_rag.adapters.memory import EchoLLM
from agentic_rag.errors import BackendUnavailable, LlmDisabled
from agentic_rag.generation import queued_llm
from agentic_rag.generation.queued_llm import QueuedLLM
from agentic_rag.ports import LLM
from agentic_rag.testing.conformance import LLMConformance
from agentic_rag.types import GenerationOptions, Message

T = TypeVar("T")
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


class TestQueuedLLM(LLMConformance):
    @pytest.fixture
    def llm(self) -> LLM:
        return QueuedLLM(EchoLLM())

    @pytest.fixture
    def disabled_llm(self) -> LLM:
        return QueuedLLM(EchoLLM(error=LlmDisabled("no model", backend="memory")))

    @pytest.fixture
    def unavailable_llm(self) -> LLM:
        return QueuedLLM(EchoLLM(error=BackendUnavailable("timeout", backend="memory")))


class SingleLLM(EchoLLM):
    """Fails when two calls overlap, and remembers the questions in the order it got them."""

    def __init__(self) -> None:
        super().__init__()
        self.questions: list[str] = []
        self._free = threading.Lock()

    @contextmanager
    def _alone(self, messages: Sequence[Message]) -> Iterator[None]:
        assert self._free.acquire(blocking=False), "two calls at once"
        self.questions.append(messages[-1].content)
        try:
            yield
        finally:
            self._free.release()

    def generate(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> str:
        with self._alone(messages):
            return super().generate(messages, options)

    def stream(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> Generator[str, None, None]:
        with self._alone(messages):
            yield "a piece"
            if messages[-1].content == "broken":
                raise BackendUnavailable("cut", backend="memory")
            yield "another piece"


class UnfairLock:
    """Lets the last thread in first, which `threading.Lock` is free to do."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._held = False
        self._waiting: list[object] = []

    def acquire(self) -> None:
        me = object()
        with self._changed:
            self._waiting.append(me)
            self._changed.wait_for(lambda: not self._held and self._waiting[-1] is me)
            self._waiting.pop()
            self._held = True

    def release(self) -> None:
        with self._changed:
            self._held = False
            self._changed.notify_all()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()


def ask(question: str) -> list[Message]:
    return [Message("user", question)]


def in_background(call: Callable[[], T]) -> "Future[T]":
    """Start the call and give it time to join the queue. A stuck one does not stop pytest."""
    future: Future[T] = Future()

    def run() -> None:
        try:
            future.set_result(call())
        except BaseException as error:
            future.set_exception(error)

    threading.Thread(target=run, daemon=True).start()
    time.sleep(0.05)
    return future


def test_calls_are_answered_one_at_a_time_in_order_of_arrival(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(queued_llm, "threading", SimpleNamespace(Lock=UnfairLock))
    model = SingleLLM()
    llm = QueuedLLM(model)
    first = llm.stream(ask("first"))
    next(first)
    waiting: list[Future[object]] = [
        in_background(lambda: llm.generate(ask("second"))),
        in_background(lambda: list(llm.stream(ask("third")))),
        in_background(lambda: llm.generate_json(ask("fourth"), SCHEMA)),
    ]
    assert model.questions == ["first"]
    first.close()
    llm.generate(ask("last"))
    for call in waiting:
        call.result(timeout=5)
    assert model.questions == ["first", "second", "third", "fourth", "last"]


def read_to_the_end(streams: list[Generator[str, None, None]]) -> None:
    list(streams[0])


def close(streams: list[Generator[str, None, None]]) -> None:
    streams[0].close()


def drop(streams: list[Generator[str, None, None]]) -> None:
    streams.clear()


def fail(streams: list[Generator[str, None, None]]) -> None:
    with pytest.raises(BackendUnavailable):
        list(streams[0])


@pytest.mark.parametrize(
    ("question", "end"),
    [("hi", read_to_the_end), ("hi", close), ("hi", drop), ("broken", fail)],
)
def test_a_stream_keeps_its_place_until_it_is_over(
    question: str, end: Callable[[list[Generator[str, None, None]]], None]
) -> None:
    llm = QueuedLLM(SingleLLM())
    streams = [llm.stream(ask(question))]
    next(streams[0])
    waiting = in_background(lambda: llm.generate(ask("next")))
    assert not waiting.done()
    end(streams)
    assert waiting.result(timeout=5) == "next"


def test_a_stream_that_was_never_read_has_no_place() -> None:
    llm = QueuedLLM(SingleLLM())
    unread = llm.stream(ask("unread"))
    assert in_background(lambda: llm.generate(ask("next"))).result(timeout=5) == "next"
    unread.close()


def test_a_call_interrupted_while_it_waits_leaves_the_queue_in_order() -> None:
    # A shell starts background jobs with this signal ignored, and the test would never end.
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        pytest.skip("SIGINT is ignored in this process")
    llm = QueuedLLM(SingleLLM())
    stream = llm.stream(ask("first"))
    next(stream)
    main = threading.get_ident()
    threading.Timer(0.1, signal.pthread_kill, (main, signal.SIGINT)).start()
    with pytest.raises(KeyboardInterrupt):
        llm.generate(ask("interrupted"))
    waiting = in_background(lambda: llm.generate(ask("next")))
    assert not waiting.done()
    stream.close()
    assert waiting.result(timeout=5) == "next"
