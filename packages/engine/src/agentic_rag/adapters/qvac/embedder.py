"""Embedder and token counter on the QVAC worker."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from agentic_rag.adapters.qvac.client import BACKEND, connect, outages, raise_error
from agentic_rag.errors import BackendUnavailable, ConfigError
from agentic_rag.types import Vector

# A small batch bounds the time of one request, and the worker takes at most 32 texts.
_BATCH = 8


class QvacEmbedder:
    """Embeds texts with the model of the worker. It is also the `TokenCounter` of that model.

    The worker can still be loading when this object is made. Until it is ready, every use that
    needs the model raises `BackendUnavailable`.
    """

    def __init__(
        self,
        url: str,
        tokenizer: str | Path,
        *,
        query_prefix: str = "",
        passage_prefix: str = "",
        timeout_seconds: float = 300,
    ) -> None:
        """Load the tokenizer. The worker is called later, when it is needed.

        Args:
            url: The address of the worker, such as `http://127.0.0.1:3001`.
            tokenizer: The tokenizer of the model that the worker runs: a `tokenizer.json` file,
                or a name on the Hugging Face Hub, which is downloaded the first time. Nothing
                checks that it is the right one, and another one gives wrong counts. GTE-Large,
                the default model of the worker, has `thenlper/gte-large`.
            query_prefix: Put before each query. Some models need one: read the model card.
            passage_prefix: The same for each passage.
            timeout_seconds: How long 8 texts can take.

        Raises:
            ConfigError: If the address is not valid or the tokenizer cannot be read.
            BackendUnavailable: If the tokenizer cannot be downloaded.
        """
        self._client = connect(url, read_seconds=timeout_seconds)
        is_file = Path(tokenizer).is_file()
        try:
            self._tokenizer = (Tokenizer.from_file if is_file else Tokenizer.from_pretrained)(
                str(tokenizer)
            )
        except Exception as error:
            kind = ConfigError if is_file else BackendUnavailable
            raise kind(f"tokenizer {tokenizer}: {error}", backend=BACKEND) from error
        # The file of a model often cuts long texts.
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self._prefixes = {"query": query_prefix, "passage": passage_prefix}
        self._limits: dict[str, Any] = {}

    @property
    def dimension(self) -> int:
        """Return the length of every vector."""
        return self._limit("dimension")

    @property
    def max_tokens(self) -> int:
        """Return the longest accepted text, in tokens as `count` returns them."""
        return self._limit("max_tokens")

    def count(self, text: str) -> int:
        """Return the tokens the model reads for a passage, with its prefix and special tokens."""
        return self._count(self._prefixes["passage"] + text)

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        """Embed each text, in order. An empty text raises `AgenticRagError`."""
        return self._embed([self._prefixes["passage"] + text for text in texts])

    def embed_query(self, text: str) -> Vector:
        """Embed one search query. Its own prefix counts towards `max_tokens`."""
        return self._embed([self._prefixes["query"] + text])[0]

    def _count(self, text: str) -> int:
        return len(self._tokenizer.encode(text).ids)

    def _limit(self, name: str) -> int:
        if not self._limits:
            with outages():
                model = self._client.get("/health").json()["models"]["embedding"]
                if model["status"] != "ready":
                    raise BackendUnavailable(
                        f"the embedding model is {model['status']}", backend=BACKEND
                    )
                self._limits = model
        return int(self._limits[name])

    def _embed(self, texts: list[str]) -> list[Vector]:
        for text in texts:
            # Checked for all of them before the first request, which can take a minute.
            if (tokens := self._count(text)) > self.max_tokens:
                raise ValueError(f"text has {tokens} tokens, the limit is {self.max_tokens}")
        vectors: list[Vector] = []
        for start in range(0, len(texts), _BATCH):
            with outages():
                body = {"texts": texts[start : start + _BATCH]}
                answer = self._client.post("/v1/embed", json=body).json()
                if "error" in answer:
                    raise_error(answer["error"])
                vectors += [[float(value) for value in vector] for vector in answer["vectors"]]
        return vectors
