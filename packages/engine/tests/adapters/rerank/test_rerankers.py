"""The models are fakes with the interface of flashrank 0.2.10 and sentence-transformers 6.0."""

import importlib
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from agentic_rag.adapters.memory import PassthroughReranker
from agentic_rag.adapters.rerank import load_reranker
from agentic_rag.errors import BackendUnavailable
from agentic_rag.ports import Reranker
from agentic_rag.testing.conformance import RerankerConformance, make_chunk
from agentic_rag.types import ScoredChunk

ADAPTERS = "agentic_rag.adapters.rerank"
LIBRARIES = ("flashrank", "sentence_transformers", "torch")


def relevance(query: str, text: str) -> float:
    """Return the share of the query found in the text."""
    words = query.lower().split()
    return sum(word in text.lower() for word in words) / len(words)


class FakeRanker:
    def __init__(self, model_name: str, cache_dir: str, log_level: str) -> None:
        if not Path(cache_dir).is_dir():
            raise OSError("cannot download the model")
        self.settings = (model_name, log_level)

    def rerank(self, request: Any) -> list[dict[str, Any]]:
        if not request.passages:
            raise IndexError("the real one cannot take an empty batch")
        scored = [
            {**passage, "score": relevance(request.query, passage["text"])}
            for passage in request.passages
        ]
        return sorted(scored, key=lambda passage: passage["score"], reverse=True)


class FakeCrossEncoder:
    def __init__(self, model_name_or_path: str, *, activation_fn: Callable[[float], float]) -> None:
        self.activation_fn = activation_fn
        self.busy = False

    def predict(self, inputs: list[tuple[str, str]]) -> SimpleNamespace:
        # On an Apple GPU this ends the process.
        assert not self.busy, "two predictions at the same time"
        self.busy = True
        time.sleep(0.002)
        self.busy = False
        # The default model returns logits, which are not in [0, 1].
        logits = [20 * relevance(query, text) - 10 for query, text in inputs]
        return SimpleNamespace(tolist=lambda: [self.activation_fn(logit) for logit in logits])


def fake_sigmoid() -> Callable[[float], float]:
    return lambda logit: 1 / (1 + 2.718281828**-logit)


@pytest.fixture
def install(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    """Return a function that makes only the given libraries importable."""
    fakes: dict[str, dict[str, Any]] = {
        "flashrank": {
            "Ranker": FakeRanker,
            "RerankRequest": lambda query, passages: SimpleNamespace(
                query=query, passages=passages
            ),
        },
        "sentence_transformers": {"CrossEncoder": FakeCrossEncoder},
        "torch": {"nn": SimpleNamespace(Sigmoid=fake_sigmoid)},
    }

    def install(*names: str) -> None:
        for module in ("flashrank", "cross_encoder"):
            sys.modules.pop(f"{ADAPTERS}.{module}", None)
        for name in LIBRARIES:
            fake = ModuleType(name)
            vars(fake).update(fakes[name])
            monkeypatch.setitem(sys.modules, name, fake if name in names else None)

    yield install
    install()


@pytest.fixture
def flashrank(install: Callable[..., None], tmp_path: Path) -> Reranker:
    install("flashrank")
    module = importlib.import_module(f"{ADAPTERS}.flashrank")
    reranker: Reranker = module.FlashrankReranker(tmp_path)
    return reranker


@pytest.fixture
def cross_encoder(install: Callable[..., None]) -> Reranker:
    install("sentence_transformers", "torch")
    module = importlib.import_module(f"{ADAPTERS}.cross_encoder")
    reranker: Reranker = module.CrossEncoderReranker()
    return reranker


class TestFlashrankReranker(RerankerConformance):
    @pytest.fixture
    def reranker(self, flashrank: Reranker) -> Reranker:
        return flashrank


class TestCrossEncoderReranker(RerankerConformance):
    @pytest.fixture
    def reranker(self, cross_encoder: Reranker) -> Reranker:
        return cross_encoder


CANDIDATES = [
    ScoredChunk(make_chunk(name, text), score)
    for name, text, score in [
        ("none", "a block header", 0.9),
        ("half", "a lost key", 0.8),
        ("all", "restore the lost wallet", 0.1),
        ("half too", "the wallet", 0.0),
    ]
]


@pytest.mark.parametrize("name", ["flashrank", "cross_encoder"])
def test_the_model_decides_the_order(name: str, request: pytest.FixtureRequest) -> None:
    ranked = request.getfixturevalue(name).rerank("lost wallet", CANDIDATES)
    assert [hit.chunk.id for hit in ranked] == ["all", "half", "half too", "none"]


@pytest.mark.parametrize(
    ("name", "method"),
    [("flashrank", FakeRanker.rerank), ("cross_encoder", FakeCrossEncoder.predict)],
)
def test_a_failure_of_the_model_is_an_error_of_the_backend(
    name: str,
    method: Callable[..., object],
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reranker = request.getfixturevalue(name)

    def fail(*args: object) -> None:
        raise RuntimeError("out of memory")

    owner = FakeRanker if name == "flashrank" else FakeCrossEncoder
    monkeypatch.setattr(owner, method.__name__, fail)
    with pytest.raises(BackendUnavailable, match="out of memory") as caught:
        reranker.rerank("wallet", CANDIDATES)
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_flashrank_is_used_first(install: Callable[..., None], tmp_path: Path) -> None:
    install(*LIBRARIES)
    reranker, warnings = load_reranker(tmp_path)
    assert type(reranker).__name__ == "FlashrankReranker"
    assert warnings == []


def test_the_cross_encoder_replaces_flashrank_with_a_warning(
    install: Callable[..., None], tmp_path: Path
) -> None:
    install("sentence_transformers", "torch")
    reranker, warnings = load_reranker(tmp_path)
    assert type(reranker).__name__ == "CrossEncoderReranker"
    [warning] = warnings
    assert "flashrank" in warning


def test_a_model_that_cannot_be_loaded_is_replaced_too(
    install: Callable[..., None], tmp_path: Path
) -> None:
    install(*LIBRARIES)
    reranker, warnings = load_reranker(tmp_path / "missing")
    assert type(reranker).__name__ == "CrossEncoderReranker"
    [warning] = warnings
    assert "cannot download the model" in warning


def test_without_models_the_order_is_kept_with_a_warning_for_each(
    install: Callable[..., None], tmp_path: Path
) -> None:
    install()
    reranker, warnings = load_reranker(tmp_path)
    assert isinstance(reranker, PassthroughReranker)
    assert len(warnings) == 3
    assert "flashrank" in warnings[0]
    assert "cross-encoder" in warnings[1]
    assert "not reranked" in warnings[2]
