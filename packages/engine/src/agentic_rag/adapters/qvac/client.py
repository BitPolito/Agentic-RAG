"""The rules of the HTTP contract that the embedder and the LLM share."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from agentic_rag.errors import AgenticRagError, BackendUnavailable, ConfigError, LlmDisabled

BACKEND = "qvac"
_CONNECT_SECONDS = 5


class DeadEnd(AgenticRagError):
    """The schema leaves the model nothing to write after the text already sent."""


# The other codes, future ones included, are faults of the worker.
_REFUSALS: dict[str, type[AgenticRagError]] = {
    "invalid_request": AgenticRagError,
    "body_too_large": AgenticRagError,
    "unsupported_schema": AgenticRagError,
    "context_overflow": AgenticRagError,
    "schema_dead_end": DeadEnd,
    "llm_disabled": LlmDisabled,
}


def connect(url: str, *, read_seconds: float) -> httpx.Client:
    """Return a client for the worker. It sends nothing yet.

    Raises:
        ConfigError: If the address is not a complete HTTP address.
    """
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as error:
        raise ConfigError(f"{url}: {error}", backend=BACKEND) from error
    if parsed.scheme not in ("http", "https") or not parsed.host:
        raise ConfigError(f"{url} is not an HTTP address", backend=BACKEND)
    return httpx.Client(
        base_url=url,
        headers={"Content-Type": "application/json"},
        timeout=httpx.Timeout(read_seconds, connect=_CONNECT_SECONDS),
        # A new connection costs nothing on one machine. The worker can close one that waits just
        # when it is used again, and a limit would let open streams block the next request.
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=0),
        # A proxy of the environment must not see the texts of a service on this machine.
        trust_env=False,
    )


def encode(body: dict[str, Any]) -> bytes:
    """Return the body of a request.

    Raises:
        AgenticRagError: If a value, for example in a schema, does not exist in JSON.
    """
    try:
        return json.dumps(body, allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise AgenticRagError(f"not valid as JSON: {error}", backend=BACKEND) from error


def call(client: httpx.Client, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    """Return the JSON answer of a request, or raise its error."""
    content = None if body is None else encode(body)
    with outages():
        answer = client.request(method, path, content=content).json()
        error = answer.get("error")
    if error:
        raise_error(error)
    return answer


@contextmanager
def outages() -> Iterator[None]:
    """Raise `BackendUnavailable` when the worker is not there, or something else answers."""
    try:
        yield
    except httpx.HTTPError as error:
        message = str(error) or type(error).__name__
        raise BackendUnavailable(message, backend=BACKEND) from error
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise BackendUnavailable(
            "what answers there is not a QVAC worker", backend=BACKEND
        ) from error


def raise_error(error: dict[str, Any]) -> None:
    """Raise the `Error` of the contract as an error of the engine."""
    message = f"{error['code']}: {error['message']}"
    if error["code"] == "text_too_long":
        raise ValueError(message)
    raise _REFUSALS.get(error["code"], BackendUnavailable)(message, backend=BACKEND)
