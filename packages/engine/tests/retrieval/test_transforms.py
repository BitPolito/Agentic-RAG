from collections.abc import Callable, Sequence

import pytest
from agentic_rag.adapters.memory import EchoLLM
from agentic_rag.errors import AgenticRagError, LlmDisabled
from agentic_rag.retrieval.transforms import Hyde, Rewrite
from agentic_rag.types import GenerationOptions, Message

QUESTION = "how do I get it back?"


class ScriptedLLM(EchoLLM):
    def __init__(self, answer: str) -> None:
        super().__init__()
        self.answer = answer
        self.messages: list[Message] = []

    def generate(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> str:
        self.messages = list(messages)
        return self.answer


def test_hyde_writes_a_passage_as_the_given_author() -> None:
    llm = ScriptedLLM("  A seed phrase restores a wallet.\n")
    assert Hyde(llm, persona="You write manuals.")(QUESTION) == "A seed phrase restores a wallet."
    system, user = llm.messages
    assert system.content.startswith("You write manuals. ")
    assert (system.role, user.role, user.content) == ("system", "user", QUESTION)


def test_rewrite_sends_the_question_alone() -> None:
    llm = ScriptedLLM("wallet recovery\n")
    assert Rewrite(llm)(QUESTION) == "wallet recovery"
    assert llm.messages[1].content == QUESTION


@pytest.mark.parametrize("make", [Rewrite, lambda llm: Hyde(llm, persona="")])
def test_no_text_is_an_error(make: Callable[..., Callable[[str], str]]) -> None:
    with pytest.raises(AgenticRagError, match="empty"):
        make(ScriptedLLM(" \n"))(QUESTION)
    with pytest.raises(LlmDisabled):
        make(EchoLLM(error=LlmDisabled("no model", backend="llm")))(QUESTION)
