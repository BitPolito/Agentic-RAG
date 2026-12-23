"""These tests need `TEST_REDIS_URL`, a Redis for tests only: its database is emptied."""

import os
import traceback
from collections.abc import Callable, Iterator

import pytest
from agentic_rag.adapters.cache.redis import RedisCache
from agentic_rag.errors import BackendUnavailable, ConfigError
from agentic_rag.testing.conformance import NAMESPACE, CacheConformance
from redis import Redis


@pytest.fixture
def url() -> str:
    url = os.environ.get("TEST_REDIS_URL", "")
    if not url and os.environ.get("CI"):
        pytest.fail("CI must test Redis, but TEST_REDIS_URL is not set")
    if not url:
        pytest.skip("TEST_REDIS_URL is not set, Redis is not tested")
    return url


@pytest.fixture
def server(url: str) -> Iterator[Redis]:
    server = Redis.from_url(url, decode_responses=True)
    server.flushdb()
    yield server
    server.flushdb()
    server.close()


class TestRedisCache(CacheConformance):
    @pytest.fixture
    def cache(self, url: str, server: Redis) -> RedisCache:
        return RedisCache(url)


def test_another_process_finds_the_answer(url: str, server: Redis) -> None:
    first, second = RedisCache(url), RedisCache(url)
    first.put(NAMESPACE, "chat", "q", "answer", version=first.version(NAMESPACE))
    assert second.get(NAMESPACE, "chat", "q") == "answer"
    second.drop(NAMESPACE)
    assert first.get(NAMESPACE, "chat", "q") is None


def test_every_entry_expires(url: str, server: Redis) -> None:
    cache = RedisCache(url, ttl_seconds=60)
    cache.put(NAMESPACE, "chat", "q", "answer", version=cache.version(NAMESPACE))
    lifetimes = [server.ttl(key) for key in server.scan_iter() if not key.endswith(":version")]
    assert len(lifetimes) == 1
    assert 0 < lifetimes[0] <= 60


def test_old_answers_stay_lost_when_redis_evicts_the_version(url: str, server: Redis) -> None:
    cache = RedisCache(url)
    cache.put(NAMESPACE, "chat", "q", "answer", version=cache.version(NAMESPACE))
    server.delete(*[key for key in server.scan_iter() if key.endswith(":version")])
    cache.version(NAMESPACE)
    assert cache.get(NAMESPACE, "chat", "q") is None


def test_an_outage_is_an_error_of_every_method() -> None:
    cache = RedisCache("redis://127.0.0.1:1")
    calls: list[Callable[[], object]] = [
        lambda: cache.version(NAMESPACE),
        lambda: cache.get(NAMESPACE, "chat", "q"),
        lambda: cache.put(NAMESPACE, "chat", "q", "answer", version="v"),
        lambda: cache.drop(NAMESPACE),
    ]
    for call in calls:
        with pytest.raises(BackendUnavailable) as caught:
            call()
        assert caught.value.backend == "redis"


def test_a_cache_without_a_lifetime_is_refused() -> None:
    with pytest.raises(ConfigError, match="ttl_seconds"):
        RedisCache("redis://127.0.0.1:1", ttl_seconds=0)


@pytest.mark.parametrize("url", ["redis://:pass/word@localhost", "pass://word@localhost"])
def test_an_invalid_url_is_not_quoted_in_the_error(url: str) -> None:
    with pytest.raises(ConfigError, match="URL is not valid") as caught:
        RedisCache(url)
    assert "'pass'" not in "".join(traceback.format_exception(caught.value))
