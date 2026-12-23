"""Answer cache on Redis 7 or later. Needs the `redis` extra."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import cast
from uuid import uuid4

from redis import Redis
from redis.exceptions import RedisError

from agentic_rag.errors import BackendUnavailable, ConfigError
from agentic_rag.types import Namespace


class RedisCache:
    """Finds a value only for the identical query.

    Similar questions are not enough: for the embedders measured in ADR-0009, "Why can a
    transaction be reversed?" and "Why can't a transaction be reversed?" are as close as two
    questions with the same answer.

    The version of a namespace is a random token inside the key of every entry. If Redis
    evicts it, the entries are lost, never mixed up. If Redis restarts from a snapshot older
    than the last `drop`, the old entries come back until they expire.
    """

    def __init__(self, url: str, ttl_seconds: int = 86_400) -> None:
        """Connect to `url` at the first call. Every entry expires after `ttl_seconds`.

        The timeouts of redis-py apply. Change them in the URL, as in `?socket_timeout=1`.

        Raises:
            ConfigError: If the URL or `ttl_seconds` is not valid.
        """
        if ttl_seconds < 1:
            raise ConfigError("ttl_seconds must be positive", backend="redis")
        try:
            self._redis = Redis.from_url(url, decode_responses=True)
        except ValueError:  # its message can quote a part of the password
            raise ConfigError(
                "the Redis URL is not valid. Special characters in the password must be "
                "percent-encoded, such as / as %2F",
                backend="redis",
            ) from None
        self._ttl = ttl_seconds

    def version(self, namespace: Namespace) -> str:
        """Return the current version of the namespace, starting one if there is none."""
        token = uuid4().hex
        with _outages():
            current = self._redis.set(_version_key(namespace), token, nx=True, get=True)
        return cast("str | None", current) or token

    def get(self, namespace: Namespace, kind: str, query: str) -> str | None:
        """Return the value of this kind stored for this query, else None."""
        with _outages():
            version = cast("str | None", self._redis.get(_version_key(namespace)))
            if version is None:
                return None
            value = self._redis.get(_entry_key(namespace, version, kind, query))
        return cast("str | None", value)

    def put(self, namespace: Namespace, kind: str, query: str, value: str, *, version: str) -> None:
        """Store the value under this version, where nobody finds it after a `drop`."""
        with _outages():
            self._redis.set(_entry_key(namespace, version, kind, query), value, ex=self._ttl)

    def drop(self, namespace: Namespace) -> None:
        """End the version of the namespace. Its entries stay in Redis until they expire."""
        with _outages():
            self._redis.delete(_version_key(namespace))


@contextmanager
def _outages() -> Iterator[None]:
    try:
        yield
    except RedisError as error:
        raise BackendUnavailable(str(error), backend="redis") from error


def _version_key(namespace: Namespace) -> str:
    return f"agentic_rag:cache:{namespace}:version"


def _entry_key(namespace: Namespace, version: str, kind: str, query: str) -> str:
    digest = hashlib.sha256(json.dumps([kind, query]).encode()).hexdigest()
    return f"agentic_rag:cache:{namespace}:{version}:{digest}"
