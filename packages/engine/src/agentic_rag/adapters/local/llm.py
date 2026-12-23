"""LLM on llama.cpp, for models in a GGUF file. Needs the `local` extra.

The package on PyPI is compiled for the CPU. To use an NVIDIA GPU, install it with
`CMAKE_ARGS="-DGGML_CUDA=on"` in the environment.
"""

import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

import llama_cpp
from jsonschema import SchemaError
from jsonschema.validators import validator_for
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

from agentic_rag.adapters.local.reasoning import CLOSE, OPEN, without_reasoning
from agentic_rag.errors import (
    AgenticRagError,
    BackendUnavailable,
    ConfigError,
    StructuredGenerationError,
)
from agentic_rag.types import GenerationOptions, Message

BACKEND = "llama.cpp"
TEMPERATURE = 0.2


class _CutShort(BackendUnavailable):
    """The answer reached the output limit or filled the context."""


class LlamaCppLLM:
    """Runs one generation at a time, on the GPU if llama.cpp was compiled for it.

    A call waits until the open stream is finished or closed, so a thread that generates while
    it holds an open stream waits for itself forever.
    """

    def __init__(
        self,
        model_path: Path,
        *,
        context_tokens: int = 8192,
        max_output_tokens: int | None = None,
        seed: int = 0,
        json_corrections: int = 2,
    ) -> None:
        """Load the model.

        Args:
            model_path: A GGUF file with a chat template.
            context_tokens: Room for the conversation, the reasoning and the answer together.
            max_output_tokens: Limit of the reasoning and the answer. None means the context.
            seed: The same seed and conversation give the same answer.
            json_corrections: How often `generate_json` shows the model its errors.

        Raises:
            ConfigError: If the file is missing or has no chat template.
            BackendUnavailable: If the model cannot be loaded, for example for lack of memory.
        """
        if not model_path.is_file():
            raise ConfigError(f"no model file at {model_path}", backend=BACKEND)
        try:
            self._llama = llama_cpp.Llama(
                str(model_path), n_ctx=context_tokens, n_gpu_layers=-1, verbose=False
            )
        except Exception as error:
            raise BackendUnavailable(str(error), backend=BACKEND) from error
        template = self._llama.metadata.get("tokenizer.chat_template")
        if template is None:
            # The library would use the format of Llama 2.
            raise ConfigError(f"{model_path} has no chat template", backend=BACKEND)
        self._format = Jinja2ChatFormatter(
            template,
            eos_token=self._special_token(self._llama.token_eos()),
            bos_token=self._special_token(self._llama.token_bos()),
        )
        self._max_output_tokens = max_output_tokens
        self._seed = seed
        self._json_corrections = json_corrections
        # Not an RLock: a web server can read each piece of a stream from another thread.
        self._lock = Lock()

    def generate(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> str:
        """Return the complete answer.

        Raises:
            BackendUnavailable: If the model fails, or the answer does not fit in the limits.
            AgenticRagError: If the conversation does not fit in the context, or the chat
                template of the model rejects it.
        """
        return "".join(self.stream(messages, options))

    def stream(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> Generator[str, None, None]:
        """Yield the answer in pieces, with the errors of `generate`.

        Closing the generator releases the model.
        """
        with closing(self._complete(messages, options)) as pieces:
            yield from without_reasoning(pieces)

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, Any],
        options: GenerationOptions = GenerationOptions(),
    ) -> dict[str, Any]:
        """Return an object that validates against the JSON Schema.

        The model can only write JSON, so it never reasons first and `thinking` has no effect.

        Raises:
            ValueError: If the schema is not a valid JSON Schema.
            StructuredGenerationError: If no answer was valid after the corrections.
            AgenticRagError: If llama.cpp does not support the schema, or as in `generate`.
        """
        schema = dict(schema)
        validator = validator_for(schema)
        try:
            validator.check_schema(schema)
        except SchemaError as error:
            raise ValueError(f"invalid JSON Schema: {error.message}") from error
        grammar = self._grammar(schema)
        conversation = list(messages)
        for _ in range(1 + self._json_corrections):
            raw = ""
            try:
                for piece in self._complete(conversation, options, grammar):
                    raw += piece
            except _CutShort as error:
                # The same conversation with this answer added has even less room.
                raise StructuredGenerationError(
                    str(error), backend=BACKEND, errors=[str(error)], raw=raw
                ) from error
            answer = json.loads(raw)
            # The grammar ignores rules such as `minimum`.
            errors = [f"{e.json_path}: {e.message}" for e in validator(schema).iter_errors(answer)]
            if not isinstance(answer, dict):
                errors.append("$: the answer is not an object")
            elif not errors:
                return answer
            conversation += [
                Message("assistant", raw),
                Message("user", "Correct these errors and answer again:\n" + "\n".join(errors)),
            ]
        raise StructuredGenerationError(
            "the answer does not follow the schema", backend=BACKEND, errors=errors, raw=raw
        )

    def _special_token(self, token: int) -> str:
        return "" if token == -1 else self._llama.detokenize([token], special=True).decode()

    def _grammar(self, schema: dict[str, Any]) -> llama_cpp.LlamaGrammar:
        try:
            grammar = llama_cpp.LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)
        except Exception as error:
            raise AgenticRagError(f"unsupported schema: {error}", backend=BACKEND) from error
        # The library does not check this result, and a null sampler ends the process.
        sampler = llama_cpp.llama_sampler_init_grammar(
            llama_cpp.llama_model_get_vocab(self._llama.model), grammar._grammar.encode(), b"root"
        )
        if not sampler:
            raise AgenticRagError("unsupported schema: no valid grammar", backend=BACKEND)
        llama_cpp.llama_sampler_free(sampler)
        return grammar

    def _prompt(self, messages: Sequence[Message], *, thinking: bool) -> str:
        try:
            formatted = self._format(
                messages=[asdict(message) for message in messages], enable_thinking=thinking
            )
        except Exception as error:
            # Some templates refuse a system message or two user messages in a row.
            raise AgenticRagError(f"chat template: {error}", backend=BACKEND) from error
        return str(formatted.prompt)

    def _complete(
        self,
        messages: Sequence[Message],
        options: GenerationOptions,
        grammar: llama_cpp.LlamaGrammar | None = None,
    ) -> Generator[str, None, None]:
        """Yield what the model writes, reasoning included."""
        with self._lock:
            prompt = self._prompt(messages, thinking=options.thinking and grammar is None)
            # Some templates open the reasoning themselves, so the model only closes it.
            reasoning = prompt.rstrip().endswith(OPEN)
            if reasoning and grammar:
                prompt += CLOSE
            tokens = self._llama.tokenize(prompt.encode(), add_bos=False, special=True)
            if len(tokens) >= self._llama.n_ctx():
                raise AgenticRagError(
                    f"the conversation has {len(tokens)} tokens, the context {self._llama.n_ctx()}",
                    backend=BACKEND,
                )
            if reasoning and not grammar:
                yield OPEN
            try:
                with closing(
                    self._llama.create_completion(
                        tokens,
                        max_tokens=self._max_output_tokens,
                        temperature=TEMPERATURE
                        if options.temperature is None
                        else options.temperature,
                        seed=self._seed,
                        grammar=grammar,
                        stream=True,
                    )
                ) as chunks:
                    for chunk in chunks:
                        [choice] = chunk["choices"]
                        if choice["text"]:
                            yield choice["text"]
            except Exception as error:
                # Otherwise the next generation could reuse what this one left half done.
                self._llama.reset()
                raise BackendUnavailable(str(error), backend=BACKEND) from error
            if choice["finish_reason"] == "length":
                raise _CutShort("the answer was cut short by the token limit", backend=BACKEND)
