"""Prompts with a version, supplied by the application."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from string import Template

from agentic_rag.types import Message


@dataclass(frozen=True)
class Prompt:
    """The instructions for one task.

    Attributes:
        system: Fixed text. It has no variables, so no document or question can end up in it.
        user: Template of the user message. Variables are written `$name`, and `$$` is a `$`.
    """

    name: str
    system: str
    user: str

    def __post_init__(self) -> None:
        """Refuse a template that can never be filled in."""
        if not Template(self.user).is_valid():
            raise ValueError(f"the template of prompt {self.name!r} has a '$' without a name")

    @property
    def version(self) -> str:
        """Return a short hash of both texts.

        A number written by hand would be easy to forget, and answers to the old prompt would
        still be reused.
        """
        texts = json.dumps([self.system, self.user])
        return hashlib.sha256(texts.encode()).hexdigest()[:12]

    def render(self, /, **variables: str) -> list[Message]:
        """Fill in the template. The values are copied as they are, `$` and braces included.

        Raises:
            ValueError: If a variable is missing, or the template does not use it.
        """
        template = Template(self.user)
        expected = template.get_identifiers()
        if variables.keys() != set(expected):
            raise ValueError(
                f"prompt {self.name!r} needs {', '.join(sorted(expected)) or 'no variables'}, "
                f"got {', '.join(sorted(variables)) or 'none'}"
            )
        return [Message("system", self.system), Message("user", template.substitute(variables))]


class PromptRegistry:
    """The prompts of an application, by name."""

    def __init__(self, prompts: Iterable[Prompt]) -> None:
        """Store the prompts. Raises ValueError if two have the same name."""
        self._prompts: dict[str, Prompt] = {}
        for prompt in prompts:
            if prompt.name in self._prompts:
                raise ValueError(f"two prompts are named {prompt.name!r}")
            self._prompts[prompt.name] = prompt

    def get(self, name: str) -> Prompt:
        """Return a prompt. Raises ValueError if there is none with this name."""
        if name not in self._prompts:
            raise ValueError(f"no prompt is named {name!r}, only {', '.join(self._prompts)}")
        return self._prompts[name]
