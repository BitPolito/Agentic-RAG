from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agentic_rag.adapters.qvac.embedder import QvacEmbedder
from agentic_rag.errors import AgenticRagError, BackendUnavailable, ConfigError
from agentic_rag.testing.conformance import EmbedderConformance, TokenCounterConformance


@pytest.fixture
def embedder(worker: Any, tokenizer_file: Path) -> QvacEmbedder:
    return QvacEmbedder(worker.url, tokenizer_file)


class TestQvacEmbedder(EmbedderConformance):
    @pytest.fixture
    def embedder(self, worker: Any, tokenizer_file: Path) -> QvacEmbedder:
        return QvacEmbedder(worker.url, tokenizer_file)


class TestQvacTokenCounter(TokenCounterConformance):
    @pytest.fixture
    def counter(self, stopped_url: str, tokenizer_file: Path) -> QvacEmbedder:
        # Counting needs no worker.
        return QvacEmbedder(stopped_url, tokenizer_file)


def test_prefixes_are_sent_and_counted(worker: Any, tokenizer_file: Path) -> None:
    embedder = QvacEmbedder(
        worker.url, tokenizer_file, query_prefix="query: ", passage_prefix="a passage: "
    )
    embedder.embed_query("key")
    embedder.embed_passages(["one", "two"])
    assert [body["texts"] for _, body in worker.requests] == [
        ["query: key"],
        ["a passage: one", "a passage: two"],
    ]
    assert embedder.count("key") == 3
    worker.embedding["max_tokens"] = 2
    assert QvacEmbedder(worker.url, tokenizer_file, query_prefix="a b ").count("key") == 1
    with pytest.raises(ValueError, match="3 tokens, the limit is 2"):
        QvacEmbedder(worker.url, tokenizer_file, query_prefix="a b ").embed_query("key")


def test_no_request_is_sent_if_one_text_is_too_long(embedder: QvacEmbedder, worker: Any) -> None:
    with pytest.raises(ValueError):
        embedder.embed_passages(["key"] * 40 + ["key " * 513])
    assert worker.requests == []


def test_a_text_that_only_the_worker_finds_too_long(embedder: QvacEmbedder, worker: Any) -> None:
    worker.refusal = (400, "text_too_long")
    with pytest.raises(ValueError, match="about text_too_long"):
        embedder.embed_query("key")


@pytest.mark.parametrize("status", ["loading", "failed"])
def test_limits_are_unknown_until_the_model_is_ready(
    embedder: QvacEmbedder, worker: Any, status: str
) -> None:
    ready, worker.embedding = worker.embedding, {"status": status}
    with pytest.raises(BackendUnavailable, match=status):
        _ = embedder.dimension
    worker.embedding = ready
    assert (embedder.dimension, embedder.max_tokens) == (2, 512)


@pytest.mark.parametrize(
    ("refusal", "kind"),
    [
        ((503, "model_loading"), BackendUnavailable),
        ((500, "internal"), BackendUnavailable),
        ((500, "a_code_of_the_future"), BackendUnavailable),
        ((400, "invalid_request"), AgenticRagError),
        ((413, "body_too_large"), AgenticRagError),
    ],
)
def test_refusals_raise_the_errors_of_the_engine(
    embedder: QvacEmbedder, worker: Any, refusal: tuple[int, str], kind: type[Exception]
) -> None:
    worker.refusal = refusal
    with pytest.raises(AgenticRagError, match=refusal[1]) as caught:
        embedder.embed_query("key")
    assert type(caught.value) is kind
    assert caught.value.backend == "qvac"


def test_a_worker_that_is_not_there(stopped_url: str, tokenizer_file: Path) -> None:
    embedder = QvacEmbedder(stopped_url, tokenizer_file)
    with pytest.raises(BackendUnavailable) as caught:
        embedder.embed_query("key")
    assert caught.value.backend == "qvac"


@pytest.mark.parametrize(
    "raw",
    [
        b"<html>",
        b"[]",
        b"{}",
        b'{"vectors": []}',
        b'{"vectors": [["x", 1]]}',
        b'{"vectors": [[1, 2, 3]]}',
    ],
)
def test_another_service_on_the_same_port(embedder: QvacEmbedder, worker: Any, raw: bytes) -> None:
    worker.raw = raw
    with pytest.raises(BackendUnavailable, match=r"not a QVAC worker|one vector of 2 numbers"):
        embedder.embed_query("key")


@pytest.mark.parametrize(
    "url", ["localhost:3001", "ftp://localhost", "http://", "http://host:port"]
)
def test_an_address_that_cannot_work(url: str, tokenizer_file: Path) -> None:
    with pytest.raises(ConfigError):
        QvacEmbedder(url, tokenizer_file)


def test_a_tokenizer_that_cannot_be_read(worker: Any, tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ConfigError):
        QvacEmbedder(worker.url, tmp_path / "tokenizer.json")


@pytest.mark.parametrize("name", ["no/tokenizer.json", "."])
def test_a_tokenizer_file_that_is_not_there(worker: Any, tmp_path: Path, name: str) -> None:
    with pytest.raises(ConfigError):
        QvacEmbedder(worker.url, tmp_path / name)
    if name.endswith(".json"):
        with pytest.raises(ConfigError):
            QvacEmbedder(worker.url, str(tmp_path / name))


def test_a_tokenizer_that_cannot_be_downloaded(
    worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(name: str) -> None:
        raise OSError("no network")

    monkeypatch.setattr(
        "agentic_rag.adapters.qvac.embedder.Tokenizer", SimpleNamespace(from_pretrained=offline)
    )
    with pytest.raises(BackendUnavailable, match="no network"):
        QvacEmbedder(worker.url, "thenlper/gte-large")


def test_an_empty_text_is_an_argument_that_cannot_work(embedder: QvacEmbedder, worker: Any) -> None:
    for call in (embedder.embed_query, lambda text: embedder.embed_passages(["key", text])):
        with pytest.raises(ValueError, match="empty"):
            call("")
    assert worker.requests == []


def test_the_reason_why_the_worker_refuses_to_say_its_limits(
    embedder: QvacEmbedder, worker: Any
) -> None:
    worker.health = {"error": {"code": "invalid_request", "message": "Use localhost"}}
    with pytest.raises(AgenticRagError, match="Use localhost") as caught:
        _ = embedder.max_tokens
    assert type(caught.value) is AgenticRagError


def test_the_time_limit_is_for_a_small_batch_without_the_wait_of_other_threads(
    worker: Any, tokenizer_file: Path
) -> None:
    embedder = QvacEmbedder(worker.url, tokenizer_file, timeout_seconds=0.4)
    worker.embed_seconds = 0.15
    with ThreadPoolExecutor(6) as pool:
        assert len(list(pool.map(embedder.embed_query, ["key"] * 6))) == 6
    worker.requests.clear()
    embedder.embed_passages(["key"] * 20)
    assert [len(body["texts"]) for _, body in worker.requests] == [8, 8, 4]
    worker.embed_seconds = 0.8
    with pytest.raises(BackendUnavailable, match="timed out"):
        embedder.embed_query("key")


def test_no_proxy_sees_the_texts(
    worker: Any, tokenizer_file: Path, stopped_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTP_PROXY", stopped_url)
    monkeypatch.setenv("ALL_PROXY", stopped_url)
    monkeypatch.setenv("NO_PROXY", "")
    assert QvacEmbedder(worker.url, tokenizer_file).embed_query("key")


def test_a_host_name_that_cannot_exist(tokenizer_file: Path) -> None:
    with pytest.raises(BackendUnavailable):
        QvacEmbedder(f"http://{'a' * 70}.example", tokenizer_file).embed_query("key")
