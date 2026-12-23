"""Lets many threads share a model that answers one request at a time."""

import threading
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from agentic_rag.ports import LLM
from agentic_rag.types import GenerationOptions, Message


class QueuedLLM:
    """Passes the calls to another LLM one at a time, in the order they arrive.

    A stream joins the queue when its first piece is read, and leaves it when it ends, fails or
    is closed. Close a stream you stop reading: the others wait for it, and so does a thread
    that calls the model again in the middle of its own stream.

    The wait has no time limit, because a long queue is not a fault. The wrapped LLM has to
    give up on a model that hangs.
    """

    def __init__(self, llm: LLM) -> None:
        """Wrap a model. Every caller must share this object, or there is no queue."""
        self._llm = llm
        self._arrival = threading.Lock()
        self._last = threading.Lock()  # held until the last call that arrived is over
        self._model = threading.Lock()

    def generate(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> str:
        """Return the complete answer."""
        with self._turn():
            return self._llm.generate(messages, options)

    def stream(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> Generator[str, None, None]:
        """Yield the answer in pieces."""
        with self._turn():
            yield from self._llm.stream(messages, options)

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, Any],
        options: GenerationOptions = GenerationOptions(),
    ) -> dict[str, Any]:
        """Return an object that validates against the JSON Schema."""
        with self._turn():
            return self._llm.generate_json(messages, schema, options)

    @contextmanager
    def _turn(self) -> Iterator[None]:
        # A Lock alone does not promise any order, so each call waits for the one before it.
        over = threading.Lock()
        over.acquire()
        try:
            with self._arrival:
                previous, self._last = self._last, over
            with previous:
                pass
            # Needed when the previous call was interrupted while it waited for its own turn.
            with self._model:
                yield
        finally:
            over.release()
