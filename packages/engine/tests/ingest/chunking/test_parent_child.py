"""Ported from Academy's test_pipeline_internals.py, plus the token cap and the warnings."""

import re
import time

import pytest
from agentic_rag.adapters.memory import WhitespaceTokenCounter
from agentic_rag.config import ChunkingConfig
from agentic_rag.ingest.chunking.parent_child import ChunkedDocument, Section, chunk_document
from agentic_rag.types import Block, BlockKind, Document

HASH = "0000000000002917ed80650c6174aac8dfc46f5fe36480aaef682ff6cd83c3ca"


class CharacterCounter:
    """One token per character plus two special tokens, as models add at both ends."""

    def count(self, text: str) -> int:
        return len(text) + 2


class PieceCounter:
    """Pieces of up to four letters or digits; every symbol is a token."""

    def count(self, text: str) -> int:
        return len(re.findall(r"\w{1,4}|[^\w\s]", text))


def document(*blocks: Block | str) -> Document:
    """Build a document. Text becomes one page of Markdown."""
    return Document(
        id="doc",
        namespace="n",
        source_name="doc.pdf",
        mime_type="application/pdf",
        blocks=[
            Block(kind=BlockKind.PARAGRAPH, text=block, page=number)
            if isinstance(block, str)
            else block
            for number, block in enumerate(blocks, start=1)
        ],
    )


def chunk(*blocks: Block | str, **settings: int) -> ChunkedDocument:
    return chunk_document(document(*blocks), PieceCounter(), ChunkingConfig(**settings))


def words(count: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{number}" for number in range(count))


def sentences(count: int, length: int, prefix: str = "S") -> str:
    """Build sentences of `length` words, each starting with a word of its own."""
    return " ".join(f"{prefix}{number} {words(length - 1)}." for number in range(count))


OVERSIZED = {
    "paragraph": " ".join(
        f"The block {n} has hash {HASH} and spends {HASH[::-1]}." for n in range(40)
    ),
    "one long sentence": words(3000),
    "code": "```\n" + "\n".join(f'  "txid_{n}": "{HASH}",' for n in range(200)) + "\n```",
    "table": "\n".join(f"| {n} | {HASH} | spent |" for n in range(200)),
    "formula": "$$" + " + ".join(f"x_{n}" for n in range(900)) + "$$",
    "no spaces": HASH * 60,
    "no spaces, after a heading": "# Raw data\n\n" + HASH * 60,
    "Chinese": "比特币是一种点对点的电子现金系统。" * 200,
    "indented": "```\n"
    + "\n".join(" " * 500 + f"x{n}\n" + " " * 500 for n in range(110))
    + "\n```",
}


@pytest.mark.parametrize("text", OVERSIZED.values(), ids=OVERSIZED.keys())
@pytest.mark.parametrize("counter", [CharacterCounter(), PieceCounter()], ids=["chars", "pieces"])
def test_no_child_exceeds_the_token_limit_and_no_text_is_lost(
    counter: CharacterCounter | PieceCounter, text: str
) -> None:
    config = ChunkingConfig(child_max_tokens=100)
    result = chunk_document(document(text), counter, config)

    assert len(result.chunks) > 1
    parents = {parent.id: parent.text for parent in result.parents}
    for child in result.chunks:
        assert child.text in parents[child.parent_id]
        assert child.token_count == counter.count(child.text) <= 100
    assert result.warnings == []
    # Overlap repeats text, so the source is a subsequence of the children.
    found = iter("".join(child.text for child in result.chunks))
    assert all(character in found for character in "".join(text.split()))


def test_every_child_points_at_an_existing_parent_that_contains_it() -> None:
    result = chunk(sentences(100, 20), "# Mining\n\n" + sentences(5, 9), "| a | b |\n| c | d |")

    parents = {parent.id: parent for parent in result.parents}
    assert len(parents) == len(result.parents) == 4
    assert len({child.id for child in result.chunks}) == len(result.chunks)
    for child in result.chunks:
        parent = parents[child.parent_id]
        assert child.text in parent.text
        assert (child.doc_id, child.namespace) == (parent.doc_id, parent.namespace) == ("doc", "n")
        assert (child.page, child.section) == (parent.page, parent.section)


def test_ids_are_deterministic() -> None:
    source = (sentences(20, 20), sentences(3, 10))

    assert chunk(*source) == chunk(*source)
    assert [child.id for child in chunk(*source).chunks] == [
        "doc_p0000_c0000",
        "doc_p0000_c0001",
        "doc_p0000_c0002",
        "doc_p0000_c0003",
        "doc_p0001_c0000",
    ]


def test_parents_are_whole_sentences_without_overlap() -> None:
    text = sentences(10, 10)
    parents = chunk(text, parent_words=30).parents

    assert [len(parent.text.split()) for parent in parents] == [30, 30, 40]
    assert " ".join(parent.text for parent in parents) == text


@pytest.mark.parametrize("start", ["È", "Œ", "Č", "“A", "«A"])
def test_sentences_can_start_with_an_accented_capital_or_a_quote(start: str) -> None:
    text = f"{start} la rete a verificare ogni nuovo blocco della catena principale oggi. " * 40
    result = chunk(text, parent_words=300)

    assert len(result.parents) == 2
    assert len(result.chunks) > len(result.parents)
    texts = [parent.text for parent in result.parents] + [part.text for part in result.chunks]
    assert all(text.startswith(start) and text.endswith("oggi.") for text in texts)


def test_consecutive_children_share_whole_sentences() -> None:
    children = chunk(sentences(9, 10), child_words=50, child_overlap=20).chunks

    assert [re.findall(r"S\d", child.text) for child in children] == [
        ["S0", "S1", "S2", "S3", "S4"],
        ["S3", "S4", "S5", "S6", "S7"],
        ["S6", "S7", "S8"],
    ]


def test_a_sentence_over_the_word_limit_is_cut_with_overlap() -> None:
    children = chunk(words(400), child_max_tokens=10_000).chunks

    assert [child.text.split()[0] for child in children] == ["word0", "word320"]
    assert [len(child.text.split()) for child in children] == [350, 80]


def test_the_last_window_is_never_just_overlap() -> None:
    children = chunk(words(670), child_max_tokens=10_000).chunks

    assert [len(child.text.split()) for child in children] == [350, 350]


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        ("table", "\n".join(f"| {words(5)} |" for _ in range(40))),
        ("formula", "$$" + " + ".join("x" for _ in range(200)) + "$$"),
        ("code", "```\n" + "\n".join("print(1)  # Prints. One" for _ in range(60)) + "\n```"),
    ],
)
def test_tables_formulas_and_code_are_one_child(kind: str, text: str) -> None:
    result = chunk(text, child_max_tokens=10_000)

    assert [(child.kind.value, child.text) for child in result.chunks] == [(kind, text)]


def test_code_is_cut_between_lines() -> None:
    lines = [f'"txid_{number}": "{HASH}",' for number in range(20)]
    children = chunk("```\n" + "\n".join(lines) + "\n```", child_max_tokens=100).chunks

    assert len(children) > 1
    assert [line for child in children for line in child.text.splitlines()] == [
        "```",
        *lines,
        "```",
    ]


def test_a_heading_stays_with_the_oversized_text_after_it() -> None:
    first = chunk("# Dump\n\n" + " ".join([HASH] * 30), child_max_tokens=100).chunks[0]

    assert first.text.startswith("# Dump\n\n0000")


def test_a_character_over_the_token_limit_is_an_error() -> None:
    with pytest.raises(ValueError, match="too low for a single character"):
        chunk_document(document(words(30)), CharacterCounter(), ChunkingConfig(child_max_tokens=2))


@pytest.mark.parametrize(
    "text",
    [
        "A nonce is used once.",
        "UTXO: unspent output",
        "\u54c8\u5e0c\u662f\u5355\u5411\u51fd\u6570",  # Chinese: a hash is a one-way function
        "\u30cf\u30c3\u30b7\u30e5\u306f\u4e00\u65b9\u5411\u3067\u3059\u3002",  # Japanese
        "\ube44\ud2b8\ucf54\uc778\uc740 \uc804\uc790 \ud654\ud3d0\ub2e4",  # Korean
        "```\nprint(x)\n```",
        "```\n$ ls\n```",
        "$$K = kG$$",
        "| version | 4 |",
        "|\u54c8\u5e0c|\u5355\u5411\u51fd\u6570|",
    ],
)
def test_short_content_is_one_chunk(text: str) -> None:
    result = chunk(text)

    assert [child.text for child in result.chunks] == [text]
    assert [parent.text for parent in result.parents] == [text]
    assert result.warnings == []


@pytest.mark.parametrize(
    "text",
    [
        "12",
        "- 12 -",
        "xiv",
        "3 / 20",
        "Page 3 of 10",
        "Pagina 3 di 10",
        "\u7b2c 12 \u9875 \u5171 30 \u9875",  # Chinese: page 12 of 30
        "\u7b2c12\u9875\u517130\u9875",
        "8 | Chapter 1",
        "03/05/2018 1:08pm",
        "* * *",
        "```\n2\n```",
        "| v |",
        "# A title that is long enough\n\n12",
    ],
)
def test_page_numbers_and_other_noise_are_dropped_with_a_warning(text: str) -> None:
    result = chunk(text, words(25))

    assert [child.text for child in result.chunks] == [words(25)]
    assert result.warnings == [f"dropped text that is too short to index (1): {text!r}"]


def test_a_short_slide_keeps_its_title_and_number() -> None:
    result = chunk(
        Block(kind=BlockKind.HEADING, text="Nonce", level=2, slide=1),
        Block(kind=BlockKind.PARAGRAPH, text="A number used once.", slide=1),
        Block(kind=BlockKind.PARAGRAPH, text="1", slide=1),
        Block(kind=BlockKind.HEADING, text="Thanks for listening to us", level=2, slide=2),
        Block(kind=BlockKind.PARAGRAPH, text="2", slide=2),
        Block(kind=BlockKind.HEADING, text="Only a title", level=2, slide=3),
    )

    assert [(child.text, child.section, child.slide) for child in result.chunks] == [
        ("## Nonce\n\nA number used once.\n\n1", "Nonce", 1)
    ]


def test_a_long_table_of_numbers_is_content() -> None:
    text = "\n".join(f"{n} {n * n}" for n in range(20))

    assert [child.text for child in chunk(text).chunks] == [text]


def test_the_short_end_of_a_long_text_is_not_dropped() -> None:
    result = chunk(sentences(6, 25) + " The end is short.", child_overlap=0)

    assert [child.text for child in result.chunks] == [sentences(6, 25) + " The end is short."]
    assert result.warnings == []


def test_a_short_sentence_before_a_very_long_one_is_not_dropped() -> None:
    text = f"Short start. L{words(160)}."

    assert [child.text for child in chunk(text, child_max_tokens=10_000).chunks] == [text]


def test_text_made_mostly_of_figure_captions_is_not_searchable() -> None:
    caption = f"_Figure 3-1. {words(30)}_"
    result = chunk(f"{caption} See above.", f"{caption} {words(60)}")

    assert [child.parent_id for child in result.chunks] == ["doc_p0001"]
    assert result.warnings == [f"figure captions are not searchable (1): '{caption} See above.'"]


def test_paragraphs_on_one_page_share_a_chunk_and_pages_do_not() -> None:
    first, second, third = (words(20, prefix) for prefix in "abc")
    blocks = [Block(kind=BlockKind.PARAGRAPH, text=text, page=1) for text in (first, second)]
    blocks.append(Block(kind=BlockKind.PARAGRAPH, text=third + " " + words(9), page=2))
    result = chunk(*blocks)

    assert [(child.text, child.page) for child in result.chunks] == [
        (f"{first}\n\n{second}", 1),
        (f"{third} {words(9)}", 2),
    ]


def test_slides_are_kept_in_their_own_field() -> None:
    result = chunk(Block(kind=BlockKind.PARAGRAPH, text=words(30), slide=4))

    assert result.sections == [Section("", 1, 4, 4, ["doc_p0000"])]
    [parent], [child] = result.parents, result.chunks
    assert (parent.page, parent.slide) == (child.page, child.slide) == (None, 4)


def test_the_heading_starts_the_text_and_names_the_section() -> None:
    result = chunk(
        f"{words(30)}\n\n## **OP_RETURN** and _more_\n\n{words(30)}\n\n| a | b |\n| c | d |"
    )

    assert [(child.section, child.text.splitlines()[0]) for child in result.chunks] == [
        (None, words(30)),
        ("OP_RETURN and more", "## **OP_RETURN** and _more_"),
        ("OP_RETURN and more", "| a | b |"),
    ]


def test_sections_list_every_heading_with_its_parents_and_pages() -> None:
    result = chunk(words(30), f"{words(30)}\n\n# Keys", words(30), f"{words(30)}\n\n## Empty")

    assert result.sections == [
        Section("", 1, 1, 2, ["doc_p0000", "doc_p0001"]),
        Section("Keys", 1, 2, 4, ["doc_p0002", "doc_p0003"]),
        Section("Empty", 2, 4, 4, []),
    ]
    # The heading is on another page than the text after it.
    assert result.parents[2].text == words(30)
    assert result.parents[2].section == "Keys"


def test_an_empty_document_has_no_chunks() -> None:
    assert chunk() == ChunkedDocument(parents=[], chunks=[], sections=[], warnings=[])


@pytest.mark.parametrize("overlap", [-1, 40, 50])
def test_an_overlap_that_leaves_no_room_for_new_words_is_rejected(overlap: int) -> None:
    with pytest.raises(ValueError, match="child_overlap must be"):
        ChunkingConfig(child_words=50, child_max_words=40, child_overlap=overlap)


def test_the_fake_counter_fits_the_port() -> None:
    result = chunk_document(document(words(200)), WhitespaceTokenCounter(), ChunkingConfig())

    assert [child.token_count for child in result.chunks] == [200]


@pytest.mark.parametrize(
    "blocks",
    [
        [Block(kind=BlockKind.HEADING, text=f"Name{'_' * 100_000}x", level=1)],
        [Block(kind=BlockKind.PARAGRAPH, text=f"_Figure {'1' * 200_000}{' word' * 40}")],
        [Block(kind=BlockKind.PARAGRAPH, text="word " * 40)] * 60_000,
    ],
    ids=["underscores in a heading", "a caption without an end", "many paragraphs"],
)
def test_chunking_takes_a_time_proportional_to_the_text(blocks: list[Block]) -> None:
    start = time.perf_counter()
    chunk_document(document(*blocks), WhitespaceTokenCounter(), ChunkingConfig())
    assert time.perf_counter() - start < 10
