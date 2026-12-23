import runpy
import socket
import time
from pathlib import Path
from typing import Any

import pytest
from agentic_rag.testing.conformance import make_chunk
from agentic_rag.types import ScoredChunk

EXAMPLE = Path(__file__).parents[4] / "examples" / "toy_pipeline.py"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the toy pipeline must not use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def toy() -> dict[str, Any]:
    return runpy.run_path(str(EXAMPLE))


@pytest.mark.parametrize(
    ("question", "doc_name", "label", "quote"),
    [
        ("How do I restore a lost wallet?", "wallets.md", "paragraph 2", "twelve or more words"),
        ("What links a block to the previous one?", "blocks.md", "paragraph 1", "hash of the"),
        ("Who receives the transaction fees?", "mining.md", "paragraph 2", "pays the miner"),
    ],
)
def test_the_first_citation_points_at_the_expected_document(
    toy: dict[str, Any], question: str, doc_name: str, label: str, quote: str
) -> None:
    pipeline = toy["ToyPipeline"]()
    pipeline.ingest(toy["DOCUMENTS"])

    pack = pipeline.retrieve(question)
    answer = pipeline.answer(pack)

    anchor = pack.chunks[0].anchor
    assert (anchor.doc_name, anchor.citation_label) == (doc_name, label)
    assert pack.sources[0] == doc_name
    # [ref_N] in the answer is the N-th chunk of the pack.
    cited = answer.split("\n\n---\n\n")
    assert len(cited) == len(pack.chunks) > 1
    for number, (passage, chunk) in enumerate(zip(cited, pack.chunks, strict=True), start=1):
        assert passage.startswith(f"[ref_{number}] ")
        assert chunk.text in passage
    assert quote in cited[0]


def test_fusion_weighs_both_searches(toy: dict[str, Any]) -> None:
    a, b, c = (make_chunk(name) for name in "abc")
    dense = [ScoredChunk(a, 0.9), ScoredChunk(b, 0.5)]
    lexical = [ScoredChunk(b, 8.0), ScoredChunk(c, 4.0)]

    fused = toy["ToyPipeline"]().fuse(dense, lexical)

    # 0.6 x cosine + 0.4 x lexical score divided by the best one.
    assert [hit.chunk.id for hit in fused] == ["b", "a", "c"]
    assert [hit.score for hit in fused] == pytest.approx([0.7, 0.54, 0.2])


def test_the_example_runs_in_under_two_seconds(capsys: pytest.CaptureFixture[str]) -> None:
    start = time.perf_counter()
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert time.perf_counter() - start < 2
    assert "[ref_1] wallets.md, paragraph 2" in capsys.readouterr().out
