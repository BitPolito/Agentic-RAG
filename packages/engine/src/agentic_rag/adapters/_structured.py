"""What the LLM adapters share, above all for JSON answers. Needs `jsonschema`."""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from jsonschema import SchemaError
from jsonschema.protocols import Validator
from jsonschema.validators import validator_for
from referencing.exceptions import Unresolvable

from agentic_rag.errors import AgenticRagError, BackendUnavailable, StructuredGenerationError
from agentic_rag.types import Message


class CutShort(BackendUnavailable):
    """The answer reached the output limit or filled the context."""


def schema_validator(schema: Mapping[str, Any]) -> Validator:
    """Return the validator of a schema.

    Raises:
        ValueError: If it is not a valid JSON Schema.
    """
    schema = dict(schema)
    kind = validator_for(schema)
    try:
        kind.check_schema(schema)
    except SchemaError as error:
        raise ValueError(f"invalid JSON Schema: {error.message}") from error
    return kind(schema)


def generate_object(
    complete: Callable[[Sequence[Message]], Iterable[str]],
    messages: Sequence[Message],
    validator: Validator,
    *,
    corrections: int,
    backend: str,
    final: type[Exception] | tuple[type[Exception], ...],
) -> dict[str, Any]:
    """Return the first answer that is a valid object, showing the model its errors.

    Args:
        complete: Yields the answer to a conversation in pieces.
        messages: The conversation.
        validator: The result of `schema_validator`.
        corrections: How often the model can try again.
        backend: The name to put in the error.
        final: The errors of `complete` after which another try is useless.

    Raises:
        StructuredGenerationError: If no answer was valid.
        ValueError: If the schema has a reference to nothing.
    """
    conversation = list(messages)
    errors: list[str] = []
    answered = ""
    for _ in range(1 + corrections):
        raw = ""
        try:
            for piece in complete(conversation):
                raw += piece
        except final as error:
            raise StructuredGenerationError(
                str(error), backend=backend, errors=[str(error)], raw=raw
            ) from error
        except AgenticRagError as error:
            # The errors shown to the model made the conversation too long.
            if errors and type(error) is AgenticRagError:
                raise StructuredGenerationError(
                    str(error), backend=backend, errors=errors, raw=answered
                ) from error
            raise
        answered = raw
        try:
            answer = json.loads(raw)
        except ValueError as error:
            errors = [f"$: the answer is not JSON: {error}"]
        else:
            # A grammar ignores rules such as `minimum`.
            try:
                errors = [f"{e.json_path}: {e.message}" for e in validator.iter_errors(answer)]
            except Unresolvable as error:
                raise ValueError(f"invalid JSON Schema: {error}") from error
            if not isinstance(answer, dict):
                errors.append("$: the answer is not an object")
            elif not errors:
                return answer
        conversation += [
            Message("assistant", raw),
            Message("user", "Correct these errors and answer again:\n" + "\n".join(errors)),
        ]
    raise StructuredGenerationError(
        "the answer does not follow the schema", backend=backend, errors=errors, raw=raw
    )
