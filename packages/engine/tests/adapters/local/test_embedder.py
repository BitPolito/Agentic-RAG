"""Runs on a real model, the folder in TEST_EMBEDDING_MODEL. It must publish a query prompt."""

import json
import os
from pathlib import Path
from typing import Any

import pytest
from agentic_rag.errors import BackendUnavailable, ConfigError
from agentic_rag.testing.conformance import EmbedderConformance, TokenCounterConformance

if "TEST_EMBEDDING_MODEL" not in os.environ:
    pytest.skip("TEST_EMBEDDING_MODEL is not set", allow_module_level=True)

import torch
from agentic_rag.adapters.local.embedder import SentenceTransformerEmbedder
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import BoW, StaticEmbedding
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

MODEL = Path(os.environ["TEST_EMBEDDING_MODEL"])
SETTINGS = "config_sentence_transformers.json"
TEXT = "A seed phrase restores a wallet."


@pytest.fixture(scope="module")
def model() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(str(MODEL))


class TestEmbedder(EmbedderConformance):
    @pytest.fixture
    def embedder(self, model: SentenceTransformerEmbedder) -> SentenceTransformerEmbedder:
        return model


class TestTokenCounter(TokenCounterConformance):
    @pytest.fixture
    def counter(self, model: SentenceTransformerEmbedder) -> SentenceTransformerEmbedder:
        return model


def close(vector: list[float]) -> Any:
    return pytest.approx(vector, abs=1e-3)


def test_the_published_query_prompt_is_used(model: SentenceTransformerEmbedder) -> None:
    prompt = json.loads((MODEL / SETTINGS).read_text())["prompts"]["query"]
    [plain, prefixed] = model.embed_passages([TEXT, prompt + TEXT])
    assert model.embed_query(TEXT) == close(prefixed)
    assert prefixed != close(plain)


def test_a_published_passage_prompt_is_used(
    model: SentenceTransformerEmbedder, tmp_path: Path
) -> None:
    for path in MODEL.iterdir():
        if path.name != SETTINGS:
            (tmp_path / path.name).symlink_to(path.resolve())
    settings = json.loads((MODEL / SETTINGS).read_text())
    settings["prompts"] = {"passage": "passage: "}
    (tmp_path / SETTINGS).write_text(json.dumps(settings))

    embedder = SentenceTransformerEmbedder(str(tmp_path))

    assert embedder.embed_passages([TEXT]) == [close(model.embed_passages(["passage: " + TEXT])[0])]


def test_the_given_prefixes_are_used_and_counted(model: SentenceTransformerEmbedder) -> None:
    embedder = SentenceTransformerEmbedder(str(MODEL), query_prefix="", passage_prefix="passage: ")
    assert embedder.embed_query(TEXT) == close(model.embed_passages([TEXT])[0])
    assert embedder.embed_passages([TEXT]) == [close(model.embed_passages(["passage: " + TEXT])[0])]
    assert embedder.count(TEXT) == model.count("passage: " + TEXT) > model.count(TEXT)


@pytest.mark.parametrize("prefix", ["", "passage: "])
def test_the_model_reads_every_token_up_to_the_limit(prefix: str) -> None:
    embedder = SentenceTransformerEmbedder(str(MODEL), query_prefix=prefix, passage_prefix=prefix)
    read: list[int] = []
    embedder._model[0].register_forward_pre_hook(
        lambda _, inputs: read.append(inputs[0]["input_ids"].shape[-1])
    )
    text = "key " * (embedder.max_tokens - embedder.count(""))
    assert embedder.count(text) == embedder.max_tokens

    embedder.embed_passages([text])
    embedder.embed_query(text)

    assert read == [embedder.max_tokens] * 2
    assert embedder.count(text + "key") == embedder.max_tokens + 1
    with pytest.raises(ValueError):
        embedder.embed_passages([text + "key"])
    with pytest.raises(ValueError):
        embedder.embed_query(text + "key")


def test_a_model_that_cannot_be_loaded_is_an_error_of_the_backend(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    for folder in (tmp_path, tmp_path / "missing"):
        with pytest.raises(BackendUnavailable) as caught:
            SentenceTransformerEmbedder(str(folder))
        assert caught.value.__cause__


@pytest.mark.parametrize(
    "module",
    [
        BoW(vocab=["key"]),
        StaticEmbedding(Tokenizer(WordLevel({"key": 0}, unk_token="key")), embedding_dim=4),
    ],
    ids=["none", "infinite"],
)
def test_a_model_without_a_token_limit_is_rejected(module: Any, tmp_path: Path) -> None:
    SentenceTransformer(modules=[module]).save(str(tmp_path))
    with pytest.raises(ConfigError, match="no token limit"):
        SentenceTransformerEmbedder(str(tmp_path))


def test_a_failure_while_embedding_does_not_block_the_next_call() -> None:
    embedder = SentenceTransformerEmbedder(str(MODEL))

    def fail(*args: object) -> None:
        raise torch.OutOfMemoryError("CUDA out of memory")

    hook = embedder._model[0].register_forward_pre_hook(fail)
    with pytest.raises(BackendUnavailable, match="out of memory"):
        embedder.embed_query(TEXT)
    hook.remove()
    assert embedder.embed_query(TEXT)


@pytest.mark.skipif(
    torch.cuda.is_available() or torch.backends.mps.is_available(), reason="needs a CPU alone"
)
@pytest.mark.parametrize(
    ("capabilities", "dtype"), [({}, torch.float32), ({"avx512_fp16": True}, torch.float16)]
)
def test_a_cpu_computes_16_bits_only_if_it_is_fast_at_it(
    capabilities: dict[str, bool],
    dtype: torch.dtype,
    model: SentenceTransformerEmbedder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    SentenceTransformer(str(MODEL)).half().save(str(tmp_path))
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: capabilities)

    embedder = SentenceTransformerEmbedder(str(tmp_path))

    assert embedder._model.dtype == dtype
    assert embedder.embed_query(TEXT) == pytest.approx(model.embed_query(TEXT), abs=1e-2)
