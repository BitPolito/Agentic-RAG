"""BM25 index kept in memory and updated one document at a time."""

import math
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import TypeAlias

from agentic_rag.adapters._documents import DocumentStore, top_hits
from agentic_rag.adapters.lexical.tokenizer import tokenize
from agentic_rag.errors import ConfigError
from agentic_rag.types import Chunk, Namespace, ScoredChunk

SynonymMap: TypeAlias = Mapping[str, Sequence[str]]
"""Words or phrases to search as well when a query contains the key, which is one word or name."""

Tokenizer: TypeAlias = Callable[[str], list[str]]
"""Splits a text into words. For a name with several words, the first is the whole name."""

# The usual constants: term frequency saturation and length normalisation.
K1 = 1.5
B = 0.75


class BM25Index(DocumentStore[tuple[Chunk, Counter[str]]]):
    """Lexical index that scores chunks with BM25.

    Synonyms widen the query and not the index, so changing them needs no new ingestion.
    """

    # shortcut: a search reads every chunk of the namespace, add posting lists if that gets slow.

    backend = "bm25"

    def __init__(self, synonyms: SynonymMap | None = None, tokenizer: Tokenizer = tokenize) -> None:
        """Start empty, with the synonyms of the application's domain."""
        super().__init__()
        self._tokenize = tokenizer
        self._synonyms: dict[str, list[str]] = {}
        for name, others in (synonyms or {}).items():
            # The first token of a name is the whole name.
            word = next(iter(tokenizer(name)), "")
            if not word or word != unicodedata.normalize("NFKC", name).casefold():
                raise ConfigError(f"synonym key {name!r} is not one word", backend=self.backend)
            self._synonyms[word] = tokenizer(" ".join(others))

    def replace(self, namespace: Namespace, doc_id: str, chunks: Sequence[Chunk]) -> None:
        """Make these the only chunks of the document."""
        self._write(namespace, doc_id, chunks, count_words(chunks, self._tokenize))

    def search(
        self,
        namespace: Namespace,
        query: str,
        k: int,
        *,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        """Return up to k chunks that share a word with the query, best first."""
        records = self._read(namespace)
        average = sum(counts.total() for _, counts in records) / max(len(records), 1)
        scores = [0.0] * len(records)
        for word, weight in self._weights(query).items():
            matches = [index for index, (_, counts) in enumerate(records) if word in counts]
            rarity = math.log(1 + (len(records) - len(matches) + 0.5) / (len(matches) + 0.5))
            for index in matches:
                counts = records[index][1]
                saturation = K1 * (1 - B + B * counts.total() / average)
                frequency = counts[word]
                scores[index] += weight * rarity * frequency * (K1 + 1) / (frequency + saturation)
        hits = [
            ScoredChunk(chunk, score)
            for (chunk, _), score in zip(records, scores, strict=True)
            if score > 0
        ]
        return top_hits(hits, k, doc_ids)

    def _weights(self, query: str) -> dict[str, float]:
        words = self._tokenize(query)
        weights = dict.fromkeys(words, 1.0)
        for word in words:
            others = self._synonyms.get(word, [])
            for other in others:
                # Together the synonyms weigh less than the word itself.
                weights[other] = max(weights.get(other, 0.0), 1 / (len(others) + 1))
        return weights


def count_words(
    chunks: Sequence[Chunk], tokenizer: Tokenizer = tokenize
) -> list[tuple[Chunk, Counter[str]]]:
    """Return each chunk with the number of times it contains each word."""
    return [(chunk, Counter(tokenizer(chunk.text))) for chunk in chunks]
