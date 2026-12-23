"""Turns a question into a text that is closer to the passages that answer it.

Only the dense search uses the result: the words of the question still drive the rest.
"""

from dataclasses import dataclass

from agentic_rag.errors import AgenticRagError
from agentic_rag.ports import LLM
from agentic_rag.types import GenerationOptions, Message

_HYDE_PROMPT = (
    "Write a concise factual passage of 3 to 5 sentences that directly answers the question, "
    "in the language of the question. Use precise terms and name the relevant concepts. "
    "Write continuous prose, without lists or headers."
)
_REWRITE_PROMPT = (
    "Rewrite the question as a concise and precise search query, in the same language. "
    "Remove hedging, expand abbreviations, make implicit subjects explicit and keep technical "
    "terms unchanged. Return only the query."
)


@dataclass(frozen=True)
class Hyde:
    """Writes a hypothetical answer, which is closer to real ones than the question is.

    Attributes:
        persona: Who writes the answer, such as "You are the author of a biology textbook."
    """

    llm: LLM
    persona: str

    def __call__(self, question: str) -> str:
        """Return the passage. Raises `AgenticRagError` if the model gives none."""
        return _ask(self.llm, f"{self.persona} {_HYDE_PROMPT}", question)


@dataclass(frozen=True)
class Rewrite:
    """Rewrites a vague question as a search query."""

    llm: LLM

    def __call__(self, question: str) -> str:
        """Return the query. Raises `AgenticRagError` if the model gives none."""
        return _ask(self.llm, _REWRITE_PROMPT, question)


def _ask(llm: LLM, instructions: str, question: str) -> str:
    messages = [Message("system", instructions), Message("user", question)]
    if answer := llm.generate(messages, GenerationOptions(temperature=0)).strip():
        return answer
    raise AgenticRagError("the answer is empty", backend="llm")
