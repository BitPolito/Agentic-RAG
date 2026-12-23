import random
import time
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from agentic_rag.adapters.memory import EchoLLM, WhitespaceTokenCounter
from agentic_rag.errors import LlmDisabled
from agentic_rag.retrieval.compressor import Compressor, split_pieces
from agentic_rag.types import EvidencePack, GenerationOptions, Message

WALLETS = "A wallet stores keys. It signs with them. A seed phrase restores it."
BLOCKS = "A block has a header.\n\nThe header has a hash."


class ScriptedLLM(EchoLLM):
    def __init__(self, numbers: list[int]) -> None:
        super().__init__()
        self.numbers = numbers
        self.prompt = ""
        self.schema: Mapping[str, Any] = {}

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, Any],
        options: GenerationOptions = GenerationOptions(),
    ) -> dict[str, Any]:
        self.prompt, self.schema = messages[1].content, schema
        return {"numbers": self.numbers}


def pack(*passages: str) -> EvidencePack:
    return EvidencePack(
        query="How do I restore a wallet?",
        chunks=[],
        total_candidates=3,
        ordering=[],
        deduped_passages=list(passages),
        total_tokens_estimate=99,
        truncated=True,
    )


def compress(evidence: EvidencePack, *numbers: int) -> tuple[EvidencePack, ScriptedLLM]:
    llm = ScriptedLLM(list(numbers))
    return Compressor(llm, WhitespaceTokenCounter()).compress(evidence), llm


def test_only_the_chosen_pieces_stay() -> None:
    before = pack(WALLETS, BLOCKS)
    after, llm = compress(before, 5, 3)

    assert after.deduped_passages == ["A seed phrase restores it.", "The header has a hash."]
    assert after.total_tokens_estimate == len(after.context_block().split())
    unchanged = {"deduped_passages", "total_tokens_estimate"}
    assert after.model_dump(exclude=unchanged) == before.model_dump(exclude=unchanged)
    assert before.deduped_passages == [WALLETS, BLOCKS]
    assert "How do I restore a wallet?" in llm.prompt
    assert "[3] A seed phrase restores it.\n[4] A block has a header." in llm.prompt


def test_neighbours_keep_the_text_between_them() -> None:
    after, _ = compress(pack("One.\nTwo. Three.   Four. Five."), 1, 2, 4, 5, 4)
    assert after.deduped_passages == ["One.\nTwo.\n\nFour. Five."]


def test_a_passage_without_a_chosen_piece_stays_whole() -> None:
    # Its number is in the pack, and the search found it relevant.
    after, _ = compress(pack(WALLETS, BLOCKS), 3)
    assert after.deduped_passages == ["A seed phrase restores it.", BLOCKS]


def test_the_model_can_only_choose_numbers_that_exist() -> None:
    _, llm = compress(pack(WALLETS, BLOCKS), 1)
    assert llm.schema["properties"]["numbers"]["items"] == {
        "type": "integer",
        "minimum": 1,
        "maximum": 5,
    }


@pytest.mark.parametrize("passages", [(), ("One sentence only.",), ("One.", "Another one.")])
def test_nothing_to_shorten_needs_no_model(passages: tuple[str, ...]) -> None:
    evidence = pack(*passages)
    llm = EchoLLM(error=LlmDisabled("no model", backend="llm"))
    assert Compressor(llm, WhitespaceTokenCounter()).compress(evidence) == evidence


def test_a_failure_of_the_model_is_raised() -> None:
    llm = EchoLLM(error=LlmDisabled("no model", backend="llm"))
    with pytest.raises(LlmDisabled):
        Compressor(llm, WhitespaceTokenCounter()).compress(pack(WALLETS))


@pytest.mark.parametrize(
    ("text", "pieces"),
    [
        ("One. Two! Three? Four", ["One.", "Two!", "Three?", "Four"]),
        ("It costs 1.5 coins on example.com today.", ["It costs 1.5 coins on example.com today."]),
        ("A line that\ngoes on. End.", ["A line that\ngoes on.", "End."]),
        ("# Title\n\nText.\n \nMore", ["# Title", "Text.", "More"]),
        ("\u54c8\u5e0c\u3002\u533a\u5757\u3002", ["\u54c8\u5e0c\u3002", "\u533a\u5757\u3002"]),
        (
            "Run it.\n```\na = 1. \n\nb = 2\n```\nDone.",
            ["Run it.", "```\na = 1. \n\nb = 2\n```", "Done."],
        ),
        ("```\nno. end\n\nhere", ["```\nno. end\n\nhere"]),
        ("Fees:\n| a. | b |\n| c. | d |\nEnd.", ["Fees:", "| a. | b |\n| c. | d |", "End."]),
        (" \n\n ", []),
    ],
)
def test_pieces_are_sentences_and_whole_tables_and_code(text: str, pieces: list[str]) -> None:
    assert [text[start:end] for start, end in split_pieces(text)] == pieces


def test_random_passages_give_only_text_of_the_source() -> None:
    random.seed(0)
    parts = ["Word. ", "word ", "\n", "\n\n", "```", "| a |", "\u3002", "$$", "[ref_1] ", "1.5"]
    for _ in range(500):
        text = "".join(random.choices(parts, k=random.randint(1, 30)))
        spans = split_pieces(text)
        covered = "".join(text[start:end] for start, end in spans)
        assert "".join(covered.split()) == "".join(text.split())
        if len(spans) < 2:
            continue
        numbers = random.sample(range(1, len(spans) + 1), k=random.randint(1, len(spans)))
        after, _ = compress(pack(text), *numbers)
        chosen = "".join(text[slice(*spans[number - 1])] for number in sorted(numbers))
        assert "".join(after.deduped_passages[0].split()) == "".join(chosen.split())


def test_a_long_blank_is_split_in_a_time_proportional_to_its_length() -> None:
    start = time.perf_counter()
    assert split_pieces(f"a{' ' * 100_000}b") == [(0, 100_002)]
    assert time.perf_counter() - start < 5
