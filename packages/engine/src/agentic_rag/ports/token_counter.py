"""Port for token counting."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class TokenCounter(Protocol):
    """Counts tokens the way the active embedder does."""

    def count(self, text: str) -> int:
        """Return the number of tokens in the text."""
