"""LLM that answers with the evidence it was given."""

import re
from collections.abc import Generator, Mapping, Sequence
from typing import Any

from agentic_rag.errors import AgenticRagError, StructuredGenerationError
from agentic_rag.types import GenerationOptions, Message

SEPARATOR = "\n\n---\n\n"
"""What `EvidencePack.context_block` puts between two passages."""

PASSAGE = re.compile(rf"\[ref_\d+\] .*?(?={SEPARATOR}|\Z)", re.DOTALL)


class EchoLLM:
    """Returns the `[ref_N]` passages found in the messages, or else the last message."""

    def __init__(self, error: AgenticRagError | None = None) -> None:
        """Set the error every method raises, if any."""
        self._error = error

    def generate(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> str:
        """Return the passages with their citations."""
        if self._error:
            raise self._error
        passages = [passage for message in messages for passage in PASSAGE.findall(message.content)]
        return SEPARATOR.join(passages) or messages[-1].content

    def stream(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> Generator[str, None, None]:
        """Yield the answer one line at a time."""
        yield from self.generate(messages, options).splitlines(keepends=True)

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, Any],
        options: GenerationOptions = GenerationOptions(),
    ) -> dict[str, Any]:
        """Return an object with the answer in every property.

        Raises:
            StructuredGenerationError: If a property is anything but a plain string.
        """
        answer = self.generate(messages, options)
        properties = schema.get("properties", {})
        names = dict.fromkeys([*properties, *schema.get("required", [])])
        errors = [name for name in names if properties.get(name) != {"type": "string"}]
        if errors:
            raise StructuredGenerationError(
                "only plain strings are supported", backend="memory", errors=errors, raw=answer
            )
        return dict.fromkeys(names, answer)
