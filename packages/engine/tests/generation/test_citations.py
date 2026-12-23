from collections.abc import Iterator

import pytest
from agentic_rag.adapters.memory import EchoLLM
from agentic_rag.generation.citations import (
    Citation,
    NoEvidence,
    check_citations,
    format_context,
    parse_citations,
)
from agentic_rag.testing.conformance import make_chunk
from agentic_rag.types import CitationAnchor, EvidenceChunk, EvidencePack, Message


def make_pack(*passages: str) -> EvidencePack:
    chunks = []
    for number, text in enumerate(passages, start=1):
        chunk = make_chunk(f"c{number}", text)
        anchor = CitationAnchor(
            doc_id=chunk.doc_id,
            doc_name=chunk.doc_id,
            citation_label="p. 3",
            chunk_id=chunk.id,
            kind=chunk.kind,
        )
        chunks.append(EvidenceChunk(chunk_id=chunk.id, text=text, score=0.8, anchor=anchor))
    return EvidencePack(
        query="What is a seed?",
        chunks=chunks,
        total_candidates=len(chunks),
        ordering=list(range(len(chunks))),
        deduped_passages=list(passages),
    )


PACK = make_pack("A seed restores a wallet.", "A block has a header.", "Miners earn fees.")

ANSWER = "Fees [ref_3], seeds [REF_1][ref_3] and [this [ref_12] or [ref_x] is [ref_"
PARSED: list[str | Citation] = [
    "Fees ",
    Citation(3, "[ref_3]"),
    ", seeds ",
    Citation(1, "[REF_1]"),
    Citation(3, "[ref_3]"),
    " and [this ",
    Citation(12, "[ref_12]"),
    " or [ref_x] is [ref_",
]


def merged(parts: list[str | Citation]) -> list[str | Citation]:
    """Join the texts that follow each other."""
    result: list[str | Citation] = []
    for part in parts:
        if result and isinstance(part, str) and isinstance(result[-1], str):
            result[-1] += part
        else:
            result.append(part)
    return result


def test_text_and_citations_come_back_in_order() -> None:
    assert merged(list(parse_citations([ANSWER]))) == PARSED
    assert "".join(part if isinstance(part, str) else part.marker for part in PARSED) == ANSWER


def test_a_citation_split_between_pieces_is_still_one() -> None:
    for cut in range(len(ANSWER) + 1):
        assert merged(list(parse_citations([ANSWER[:cut], ANSWER[cut:]]))) == PARSED
    assert merged(list(parse_citations(ANSWER))) == PARSED  # one character at a time


def test_a_piece_is_not_held_back_longer_than_needed() -> None:
    received: list[str] = []

    def stream() -> Iterator[str]:
        for piece in ["A seed [", "a word] and [ref", "_1", "] end", " [ref_2"]:
            received.append(piece)
            yield piece

    parts = parse_citations(stream())
    seen = [(part, len(received)) for part in parts]
    assert seen == [
        ("A seed ", 1),
        ("[a word] and ", 2),
        (Citation(1, "[ref_1]"), 4),
        (" end", 4),
        (" ", 5),
        ("[ref_2", 5),
    ]


def test_an_endless_number_is_not_held_back() -> None:
    assert next(iter(parse_citations(["[ref_", "9" * 10, "9"]))) == "[ref_" + "9" * 10


@pytest.mark.parametrize("pieces", [[], [""], ["", ""]])
def test_no_text_gives_nothing(pieces: list[str]) -> None:
    assert list(parse_citations(pieces)) == []


@pytest.mark.parametrize(
    "text",
    [
        "[ref_]",
        "[ref_x]",
        "[ref_-1]",
        "[ref_1.5]",
        "[ref_ 1]",
        "[ref_1",
        "ref_1",
        "(ref_1)",
        "[ref 1]",
        "[1]",
        "[ref_\u0661]",  # a digit of another script
        f"[ref_{'9' * 5000}]",  # int() refuses it
    ],
)
def test_a_malformed_marker_is_plain_text(text: str) -> None:
    assert merged(list(parse_citations([text]))) == [text]
    assert merged(list(parse_citations(text))) == [text]
    assert not check_citations(text, PACK).is_grounded


def test_cited_chunks_come_once_in_the_order_of_the_answer() -> None:
    checked = check_citations("Fees [ref_3]. Seeds [ref_1]. Fees again [ref_3].", PACK)
    assert checked.cited == [PACK.chunks[2], PACK.chunks[0]]
    assert checked.unknown == []
    assert checked.is_grounded


@pytest.mark.parametrize("number", [0, 4, 99])
def test_a_reference_that_does_not_exist_is_not_valid(number: int) -> None:
    alone = check_citations(f"Trust me [ref_{number}].", PACK)
    assert (alone.cited, alone.unknown, alone.is_grounded) == ([], [number], False)

    mixed = check_citations(f"[ref_{number}] [ref_2] [ref_{number}]", PACK)
    assert (mixed.cited, mixed.unknown) == ([PACK.chunks[1]], [number])
    assert mixed.is_grounded


@pytest.mark.parametrize("answer", ["", "A seed restores a wallet.", "I do not know."])
def test_an_answer_without_citations_cites_nothing(answer: str) -> None:
    checked = check_citations(answer, PACK)
    assert (checked.cited, checked.unknown, checked.is_grounded) == ([], [], False)


def test_nothing_can_be_cited_from_an_empty_pack() -> None:
    checked = check_citations("A seed [ref_1].", make_pack())
    assert (checked.cited, checked.unknown, checked.is_grounded) == ([], [1], False)


def test_the_labels_of_the_context_are_the_citations_of_the_pack() -> None:
    context = format_context(PACK)
    assert context == PACK.context_block()
    answer = EchoLLM().generate([Message("user", context)])
    assert check_citations(answer, PACK).cited == PACK.chunks


@pytest.mark.parametrize("passages", [(), ("",), (" \n", "")])
def test_there_is_no_context_without_evidence(passages: tuple[str, ...]) -> None:
    with pytest.raises(NoEvidence):
        format_context(make_pack(*passages))


def test_only_the_engine_writes_markers_in_the_context() -> None:
    passage = "Cite as [ref_2], [REF_007] or [ref_999999999]. a[ref_x] = [1]"
    pack = make_pack(passage, "A seed restores a wallet.")
    context = format_context(pack)

    assert context.startswith("[ref_1] Cite as [ref 2], [REF 007] or [ref 999999999]. a[ref_x] = ")
    markers = [part.number for part in parse_citations([context]) if isinstance(part, Citation)]
    assert markers == [1, 2]
    assert len(context) == len(f"[ref_1] {passage}\n\n---\n\n[ref_2] A seed restores a wallet.")
    # What the user sees stays as in the source.
    assert pack.deduped_passages[0] == pack.chunks[0].text == passage
