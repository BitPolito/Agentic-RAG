"""The 8 study actions of BitPolito Academy, as configuration for `run_task`."""

import re
from collections.abc import Sequence

from agentic_rag.agent.tasks import Task
from agentic_rag.generation.prompts import Prompt
from agentic_rag.types import GenerationOptions

from .prompts import SYSTEM_PROMPTS

PROMPTS = {
    name: Prompt(name, system, "Contesto:\n$context\n\nDomanda: $question")
    for name, system in SYSTEM_PROMPTS.items()
}

# shortcut: only these English forms, ask a model for the two names if students write others.
_TWO_SIDES = re.compile(
    r"(?:.*\b(?:compare|between) )?(.+?) (?:vs\.?|versus|compared (?:to|with)) (.+)"
    r"|(?:how do(?:es)? )?(.+?) differs? from (.+)"
    r"|.*\b(?:compare|between) (.+?) (?:and|with|to) (.+)",
    re.IGNORECASE,
)


def two_sides(question: str) -> Sequence[str]:
    """Return the two things a question compares, or the whole question."""
    # Single spaces keep the pattern simple, and fast on a question full of blanks.
    match = _TWO_SIDES.fullmatch(" ".join(question.split()).rstrip("?. "))
    return [side for side in match.groups() if side] if match else [question]


TASKS = {
    task.name: task
    for task in (
        Task("explain", PROMPTS["explain"]),
        Task("summarize", PROMPTS["summarize"], must_cite=False),
        Task("retrieve", None),
        Task("open_questions", PROMPTS["open_questions"], must_cite=False),
        Task("quiz", PROMPTS["quiz"]),
        Task("oral", PROMPTS["oral"]),
        Task(
            "derive",
            PROMPTS["derive"],
            queries=two_sides,
            options=GenerationOptions(thinking=True),
        ),
        Task("compare", PROMPTS["compare"], queries=two_sides),
    )
}
