"""Embedder and token counter on sentence-transformers models. Needs the `local` extra."""

import math
from collections.abc import Sequence
from threading import Lock
from typing import Literal

import torch
from sentence_transformers import SentenceTransformer

from agentic_rag.errors import BackendUnavailable, ConfigError
from agentic_rag.types import Vector


class SentenceTransformerEmbedder:
    """Embeds texts on the GPU if there is one. It is also the `TokenCounter` of its model.

    Most CPUs compute a model published in 16 bits faster in 32, which take twice the memory. There
    it is converted.
    """

    def __init__(
        self,
        model_name: str,
        *,
        query_prefix: str | None = None,
        passage_prefix: str | None = None,
    ) -> None:
        """Load the model, downloading it into the Hugging Face cache the first time.

        Args:
            model_name: A name on the Hugging Face Hub, or a local folder.
            query_prefix: Put before each query. None uses what the model publishes. Many models
                need a prefix and publish none, such as E5: read the model card.
            passage_prefix: The same for each passage.

        Raises:
            BackendUnavailable: If the model cannot be downloaded or loaded.
            ConfigError: If the model does not say how long a text can be.
        """
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as error:
            raise BackendUnavailable(str(error), backend="sentence-transformers") from error
        # None for a bag of words, infinite for static embeddings.
        if self._model.max_seq_length in (None, math.inf):
            raise ConfigError(f"{model_name} has no token limit", backend="sentence-transformers")
        if (
            self._model.device.type == "cpu"
            and self._model.dtype == torch.float16
            and not torch.cpu.get_capabilities().get("avx512_fp16")
        ):
            self._model.float()
        published = self._model.prompts
        # encode_document ignores a published "passage" prompt, so the choice is made here.
        self._prefixes = {
            "query": published.get("query", "") if query_prefix is None else query_prefix,
            "document": published.get("document") or published.get("passage", "")
            if passage_prefix is None
            else passage_prefix,
        }
        # Two predictions at the same time crash the process on an Apple GPU, and counting
        # turns off the truncation of the tokenizer that a prediction uses.
        self._lock = Lock()

    @property
    def dimension(self) -> int:
        """Return the length of every vector."""
        return int(self._model.get_embedding_dimension())

    @property
    def max_tokens(self) -> int:
        """Return the longest accepted text, in tokens as `count` returns them."""
        return int(self._model.max_seq_length)

    def count(self, text: str) -> int:
        """Return the tokens the model reads for a passage, with its prefix and special tokens."""
        with self._lock:
            return self._count(text, "document")

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        """Embed each text, in order."""
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> Vector:
        """Embed one search query. Its own prefix counts towards `max_tokens`."""
        return self._embed([text], "query")[0]

    def _count(self, text: str, task: Literal["query", "document"]) -> int:
        features = self._model.preprocess(
            [text],
            prompt=self._prefixes[task],
            task=task,
            processing_kwargs={"text": {"truncation": False}},
        )
        return int(features["input_ids"].shape[-1])

    def _embed(self, texts: Sequence[str], task: Literal["query", "document"]) -> list[Vector]:
        with self._lock:
            for text in texts:
                # The model would cut a longer text without a word.
                if (tokens := self._count(text, task)) > self.max_tokens:
                    raise ValueError(f"text has {tokens} tokens, the limit is {self.max_tokens}")
            try:
                vectors: list[Vector] = self._model.encode(
                    list(texts), prompt=self._prefixes[task], task=task, show_progress_bar=False
                ).tolist()
            except Exception as error:
                raise BackendUnavailable(str(error), backend="sentence-transformers") from error
            return vectors
