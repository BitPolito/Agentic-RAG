"""LLM on the QVAC worker."""

import json
from collections.abc import Generator, Iterator, Mapping, Sequence
from typing import Any

import httpx

from agentic_rag.adapters._structured import generate_object, schema_validator
from agentic_rag.adapters.qvac.client import BACKEND, DeadEnd, connect, encode, outages, raise_error
from agentic_rag.errors import BackendUnavailable
from agentic_rag.types import GenerationOptions, Message


class _CutShort(BackendUnavailable):
    """The answer reached the output limit or filled the context."""


class QvacLLM:
    """Generates with the model of the worker, which answers one request at a time.

    Many threads can share this object: the worker queues their requests in order of arrival,
    so `QueuedLLM` is not needed. The wait has no limit as long as the worker is alive.
    """

    def __init__(
        self,
        url: str,
        *,
        max_output_tokens: int | None = None,
        seed: int = 0,
        json_corrections: int = 2,
        silence_seconds: float = 60,
    ) -> None:
        """Remember the settings. The worker is called later, when it is needed.

        Args:
            url: The address of the worker, such as `http://127.0.0.1:3001`.
            max_output_tokens: Limit of the reasoning and the answer. None means the context.
            seed: The same seed and conversation give the same answer on the same machine.
            json_corrections: How often `generate_json` shows the model its errors.
            silence_seconds: After how long without a sign of life the worker is considered
                dead. It gives one every 15 seconds.

        Raises:
            ConfigError: If the address is not valid.
        """
        self._client = connect(url, read_seconds=silence_seconds)
        self._settings: dict[str, Any] = {"seed": seed}
        if max_output_tokens is not None:
            self._settings["max_output_tokens"] = max_output_tokens
        self._json_corrections = json_corrections

    def generate(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> str:
        """Return the complete answer.

        Raises:
            LlmDisabled: If the worker runs without a language model.
            BackendUnavailable: If the worker fails, or the answer does not fit in the limits.
            AgenticRagError: If the conversation does not fit in the context.
        """
        return "".join(self.stream(messages, options))

    def stream(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> Generator[str, None, None]:
        """Yield the answer in pieces, with the errors of `generate`.

        Closing the generator stops the model.
        """
        return self._complete(messages, options)

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, Any],
        options: GenerationOptions = GenerationOptions(),
    ) -> dict[str, Any]:
        """Return an object that validates against the JSON Schema.

        The model can only write JSON, so it never reasons first and `thinking` has no effect.

        Raises:
            ValueError: If the schema is not a valid JSON Schema.
            StructuredGenerationError: If no answer was valid after the corrections.
            AgenticRagError: If the worker does not support the schema, or as in `generate`.
        """
        validator = schema_validator(schema)
        return generate_object(
            lambda conversation: self._complete(conversation, options, dict(schema)),
            messages,
            validator,
            corrections=self._json_corrections,
            backend=BACKEND,
            final=(_CutShort, DeadEnd),
        )

    def _complete(
        self,
        messages: Sequence[Message],
        options: GenerationOptions,
        schema: dict[str, Any] | None = None,
    ) -> Generator[str, None, None]:
        body: dict[str, Any] = {
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "thinking": options.thinking,
            **self._settings,
        }
        if options.temperature is not None:
            body["temperature"] = options.temperature
        if schema is not None:
            body["schema"] = schema
        content = encode(body)
        with outages(), self._client.stream("POST", "/v1/generate", content=content) as response:
            if response.status_code != httpx.codes.OK:
                raise_error(json.loads(response.read())["error"])
            for event in _events(response):
                if event["type"] == "text":
                    yield event["text"]
                elif event["type"] == "error":
                    raise_error(event["error"])
                elif event["type"] == "done":
                    if event["stop_reason"] == "length":
                        raise _CutShort("the answer was cut short by the limit", backend=BACKEND)
                    return
        raise BackendUnavailable("the answer was interrupted", backend=BACKEND)


def _events(response: httpx.Response) -> Iterator[dict[str, Any]]:
    # Not iter_lines, which also splits at characters that a text can contain, such as U+2028.
    rest = b""
    for chunk in response.iter_bytes():
        *lines, rest = (rest + chunk).split(b"\n")
        yield from map(json.loads, lines)
