"""Port for language models."""

from collections.abc import Generator, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from agentic_rag.types import GenerationOptions, Message


@runtime_checkable
class LLM(Protocol):
    """Text generation. Reasoning text is never part of the output.

    Every method raises `LlmDisabled` when the backend runs without a model.
    """

    def generate(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> str:
        """Return the complete answer."""

    def stream(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> Generator[str, None, None]:
        """Yield the answer in pieces. Closing the generator releases the model.

        Raises:
            BackendUnavailable: If the stream stops before the answer is complete.
        """

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, Any],
        options: GenerationOptions = GenerationOptions(),
    ) -> dict[str, Any]:
        """Return an object that validates against the JSON Schema.

        Raises:
            StructuredGenerationError: If the adapter's correction rounds gave no valid JSON.
        """
