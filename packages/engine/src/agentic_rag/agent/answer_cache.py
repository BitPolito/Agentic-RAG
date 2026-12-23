"""Keeps the answers of tasks, each under everything it depends on (ADR-0009)."""

import hashlib
import json
from dataclasses import dataclass, fields, is_dataclass

from pydantic import BaseModel

import agentic_rag
from agentic_rag.ports import Cache
from agentic_rag.types import EvidencePack


@dataclass(frozen=True)
class AnswerCache:
    """A cache, and the name of what the engine cannot read by itself.

    Attributes:
        setup: Names the models of the LLM, the embedder and the reranker with their settings,
            the stores if more than one application uses the cache, and the version of the
            application's own functions. Change it when one of them changes, or the old answers
            are still given.
    """

    cache: Cache
    setup: str


class StoredAnswer(BaseModel):
    """The value in the cache. The citations are found again in the text."""

    text: str
    pack: EvidencePack


def answer_kind(name: str, *inputs: object) -> str:
    """Return a cache kind that changes with every input and with the engine's version."""
    texts = json.dumps([agentic_rag.__version__, *map(describe, inputs)])
    return f"{name}:{hashlib.sha256(texts.encode()).hexdigest()}"


def describe(value: object) -> object:
    """Return every setting in a value, as JSON data.

    It reads the fields of dataclasses, so a new one is included without a change here.
    Anything it cannot read, such as an adapter or a function, gives only its name.
    """
    if value is None or isinstance(value, str | int | float):
        return value
    if isinstance(value, list | tuple):
        return [describe(item) for item in value]
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        settings = {field.name: describe(getattr(value, field.name)) for field in fields(value)}
        return {"type": type(value).__qualname__, **settings}
    named = value if hasattr(value, "__qualname__") else type(value)
    return f"{named.__module__}.{named.__qualname__}"
