"""Values exchanged with the LLM port."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Message:
    """One turn of a conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class GenerationOptions:
    """Settings of one generation. A temperature of None means the adapter's default."""

    temperature: float | None = None
    thinking: bool = False
