import runpy
import socket
import time
from pathlib import Path
from typing import Any

import pytest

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


def test_the_example_runs_in_under_two_seconds(capsys: pytest.CaptureFixture[str]) -> None:
    start = time.perf_counter()
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert time.perf_counter() - start < 2
    assert "[ref_1] wallets.md, paragraph 2" in capsys.readouterr().out
