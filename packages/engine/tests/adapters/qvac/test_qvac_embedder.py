from pathlib import Path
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


@pytest.mark.parametrize("raw", [b"<html>", b"[]", b"{}"])
def test_another_service_on_the_same_port(embedder: QvacEmbedder, worker: Any, raw: bytes) -> None:
    worker.raw = raw
    with pytest.raises(BackendUnavailable, match="not a QVAC worker"):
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
