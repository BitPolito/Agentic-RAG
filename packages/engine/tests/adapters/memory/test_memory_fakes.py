"""What the fakes promise beyond the ports."""

import math

import pytest
from agentic_rag.adapters.memory import (
    EchoLLM,
    HashEmbedder,
    InMemoryLexicalIndex,
    PassthroughReranker,
)
from agentic_rag.errors import ConfigError, StructuredGenerationError
from agentic_rag.testing.conformance import make_chunk
from agentic_rag.types import Message, ScoredChunk

NS, DOC = make_chunk("c1").namespace, make_chunk("c1").doc_id


def cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return dot / (math.hypot(*left) * math.hypot(*right))


def test_hash_embedder_is_the_same_in_every_process() -> None:
    # hash() would give another vector on each run.
    assert HashEmbedder(dimension=4).embed_query("bitcoin") == [1.0, 1.0, 1.0, 4.0]


def test_hash_embedder_puts_similar_texts_closer() -> None:
    embedder = HashEmbedder()
    query = embedder.embed_query("restore a wallet")
    close, far = embedder.embed_passages(["Restoring wallets", "Block height"])
    assert cosine(query, close) > cosine(query, far)


@pytest.mark.parametrize("settings", [{"dimension": 0}, {"max_tokens": 0}])
def test_hash_embedder_rejects_invalid_settings(settings: dict[str, int]) -> None:
    with pytest.raises(ConfigError) as caught:
        HashEmbedder(**settings)
    assert caught.value.backend == "memory"


def test_lexical_index_weighs_rare_words_and_short_chunks_more() -> None:
    index = InMemoryLexicalIndex()
    texts = {
        "common": "wallet",
        "rare": "seed",
        "long": "wallet with many other words around it",
    }
    index.replace(NS, DOC, [make_chunk(name, text) for name, text in texts.items()])
    hits = index.search(NS, "Wallet SEED", 3)
    assert [hit.chunk.id for hit in hits] == ["rare", "common", "long"]


def test_passthrough_reranker_keeps_the_order() -> None:
    candidates = [ScoredChunk(make_chunk(f"c{n}"), score) for n, score in enumerate([2.0, 9.0, 0])]
    ranked = PassthroughReranker().rerank("key", candidates)
    assert [hit.chunk for hit in ranked] == [hit.chunk for hit in candidates]


EVIDENCE = "[ref_1] A seed\n\nrestores a wallet.\n\n---\n\n[ref_2] A block has a header."


def test_echo_llm_returns_only_the_evidence_with_its_citations() -> None:
    messages = [
        Message("system", "Cite the evidence."),
        Message("user", f"Evidence:\n\n{EVIDENCE}"),
        Message("user", "What is a seed?"),
    ]
    llm = EchoLLM()
    assert llm.generate(messages) == EVIDENCE
    assert list(llm.stream(messages)) == EVIDENCE.splitlines(keepends=True)
    assert llm.generate_json(messages, {"properties": {"answer": {"type": "string"}}}) == {
        "answer": EVIDENCE
    }


def test_echo_llm_without_evidence_repeats_the_last_message() -> None:
    messages = [Message("system", "Be brief."), Message("user", "What is a seed?")]
    assert EchoLLM().generate(messages) == "What is a seed?"


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"answer": {"type": "string", "enum": ["yes", "no"]}}},
        {"properties": {}, "required": ["answer"]},
    ],
)
def test_echo_llm_never_returns_json_it_cannot_validate(schema: dict[str, object]) -> None:
    with pytest.raises(StructuredGenerationError, match="plain strings") as caught:
        EchoLLM().generate_json([Message("user", "Is it a seed?")], schema)
    assert caught.value.errors == ("answer",)
    assert caught.value.raw == "Is it a seed?"
