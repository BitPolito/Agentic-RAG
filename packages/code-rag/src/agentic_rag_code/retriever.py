"""From a question to the code that answers it."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import chain, islice, zip_longest
from typing import Literal

from agentic_rag.errors import BackendUnavailable, IndexNotFound
from agentic_rag.retrieval.hybrid import HybridRetriever, RetrievalResult
from agentic_rag.types import BlockKind, Chunk, EvidenceChunk, EvidencePack, Namespace
from pydantic import BaseModel, Field

from agentic_rag_code.ports import CodeGraphStore
from agentic_rag_code.types import EdgeType, Symbol, SymbolKind

_DIRECTIONS: tuple[Literal["out", "in"], ...] = ("out", "in")


class ExpansionConfig(BaseModel):
    """How much code to add around what the search found.

    Attributes:
        depth: Longest chain of calls to follow from a found symbol, the direct ones first.
        max_neighbors: Most symbols to add, besides those of `EvidenceConfig.max_evidence`.
    """

    depth: int = Field(default=2, ge=1)
    max_neighbors: int = Field(default=10, ge=0)


@dataclass(frozen=True)
class CodeRetriever(HybridRetriever):
    """Searches like `HybridRetriever`, then adds what the found symbols call and what calls them.

    A neighbour can be told from a found symbol because its `chunk_id` is the id of the symbol.
    The neighbours take only the tokens that the search leaves free, so they never replace a found
    symbol. If the graph is unavailable the result is the one of the search, with a warning.

    The chunks must come from `chunk_file`, and `evidence_builder` must use `code_anchor`.
    """

    graph: CodeGraphStore = field(kw_only=True)
    expansion: ExpansionConfig = field(default_factory=ExpansionConfig, kw_only=True)

    def retrieve(self, namespace: Namespace, question: str) -> RetrievalResult:
        """Find the code for a question. The neighbours come last and have no scores.

        Raises:
            BackendUnavailable: If both searches failed and a retry may work.
            IndexNotFound: If neither index has the namespace.
        """
        found = super().retrieve(namespace, question)
        # A found symbol that did not fit would lose its place to a neighbour.
        if found.pack.truncated:
            return found
        try:
            neighbors = self._neighbors(namespace, found.pack)
            sources = self.parent_store.get_many(namespace, [symbol.id for symbol in neighbors])
        except (BackendUnavailable, IndexNotFound) as error:
            warning = f"the graph is not used: {error.backend}: {error}"
            return RetrievalResult(found.pack, [*found.warnings, warning])

        warnings = list(found.warnings)
        if missing := [symbol.id for symbol in neighbors if symbol.id not in sources]:
            warnings.append(f"symbols of the graph without text: {', '.join(missing)}")
        texts = [(symbol, sources[symbol.id].text) for symbol in neighbors if symbol.id in sources]
        return RetrievalResult(self._add(namespace, found.pack, texts), warnings)

    def _neighbors(self, namespace: Namespace, pack: EvidencePack) -> list[Symbol]:
        """Take one neighbour of each found symbol in turn, so that no symbol fills the pack.

        A module is left out: its text is the whole file.
        """
        found = dict.fromkeys(chunk.anchor.symbol for chunk in pack.chunks if chunk.anchor.symbol)
        lists = [
            self.graph.neighbors(
                namespace, symbol, {EdgeType.CALLS}, self.expansion.depth, direction=direction
            )
            for symbol in found
            for direction in _DIRECTIONS
        ]
        turns = chain.from_iterable(zip_longest(*lists))
        new = {
            symbol.id: symbol
            for symbol in turns
            if symbol and symbol.kind is not SymbolKind.MODULE and symbol.id not in found
        }
        return list(islice(new.values(), self.expansion.max_neighbors))

    def _add(
        self, namespace: Namespace, pack: EvidencePack, texts: Sequence[tuple[Symbol, str]]
    ) -> EvidencePack:
        """Add each symbol that fits in the budget and is not already in a passage."""
        builder = self.evidence_builder
        for symbol, text in texts:
            if any(text in passage for passage in pack.deduped_passages):
                continue
            passages = [*pack.deduped_passages, text]
            longer = pack.model_copy(update={"deduped_passages": passages})
            tokens = builder.token_counter.count(longer.context_block())
            if tokens > builder.config.max_tokens:
                continue
            chunk = Chunk(
                id=symbol.id,
                parent_id=symbol.id,
                doc_id=symbol.path,
                namespace=namespace,
                text=text,
                kind=BlockKind.CODE,
                token_count=builder.token_counter.count(text),
                line_start=symbol.line_start,
                line_end=symbol.line_end,
            )
            anchor = builder.make_anchor(chunk)
            evidence = EvidenceChunk(chunk_id=symbol.id, text=text, score=0.0, anchor=anchor)
            pack = longer.model_copy(
                update={
                    "chunks": [*pack.chunks, evidence],
                    "ordering": [*pack.ordering, pack.total_candidates],
                    "total_candidates": pack.total_candidates + 1,
                    "total_tokens_estimate": tokens,
                    "sources": list(dict.fromkeys([*pack.sources, anchor.doc_name])),
                }
            )
        return pack
