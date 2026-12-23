"""Errors raised by adapters and the engine, split by what the caller can do next.

Invalid arguments raise `ValueError` instead.
"""

from collections.abc import Sequence
from functools import partial
from typing import Any


class AgenticRagError(Exception):
    """Base class. Raised directly when a backend rejects a request."""

    def __init__(self, message: str, *, backend: str) -> None:
        """Store the name of the backend that failed."""
        super().__init__(message)
        self.backend = backend

    def __reduce__(self) -> tuple[Any, ...]:
        """Let pickle pass the backend, which it cannot do for a keyword argument."""
        return partial(type(self), backend=self.backend), self.args, self.__dict__


class BackendUnavailable(AgenticRagError):
    """The backend cannot be reached or failed; a later retry may work."""


class IndexNotFound(AgenticRagError):
    """The namespace has never been written, or was dropped."""


class LlmDisabled(AgenticRagError):
    """The backend runs without a language model."""


class ConfigError(AgenticRagError):
    """The settings are invalid."""


class StructuredGenerationError(AgenticRagError):
    """The model did not produce JSON that validates against the schema."""

    def __init__(
        self, message: str, *, backend: str, errors: Sequence[str] = (), raw: str = ""
    ) -> None:
        """Store the validation errors and the last raw output."""
        super().__init__(message, backend=backend)
        self.errors = tuple(errors)
        self.raw = raw
