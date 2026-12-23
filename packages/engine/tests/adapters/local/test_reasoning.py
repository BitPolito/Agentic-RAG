import pytest
from agentic_rag.adapters.local.reasoning import without_reasoning


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("A seed.", "A seed."),
        ("<think>\nThe user asks...\n</think>\n\nA seed.", "A seed."),
        ("\n<think>\n\n</think>\n\nA seed.\n", "A seed.\n"),
        ("<b>A seed.</b>", "<b>A seed.</b>"),
        ("<", "<"),
        ("Write <think> and </think>.", "Write <think> and </think>."),
        ("<think>never closed", ""),
    ],
)
@pytest.mark.parametrize("size", [1, 3, 100])
def test_only_the_reasoning_is_removed(text: str, answer: str, size: int) -> None:
    pieces = [text[start : start + size] for start in range(0, len(text), size)]
    assert "".join(without_reasoning(pieces)) == answer


def test_the_answer_is_streamed_as_it_comes() -> None:
    assert list(without_reasoning(["<think>x</think>", "A", " seed", "."])) == ["A", " seed", "."]
