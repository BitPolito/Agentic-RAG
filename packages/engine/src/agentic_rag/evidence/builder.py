"""Turns ranked chunks into an EvidencePack that fits the token budget."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from agentic_rag.config import EvidenceConfig
from agentic_rag.ports import ParentStore, TokenCounter
from agentic_rag.types import (
    Chunk,
    CitationAnchor,
    EvidenceChunk,
    EvidencePack,
    Namespace,
    ScoredChunk,
)


@dataclass(frozen=True)
class EvidencePackBuilder:
    """Shows each chunk in the text of its parent, as long as the budget allows.

    Attributes:
        token_counter: Counts the whole `context_block`, markers included.
        make_anchor: Gives the document name and the label readers see, which the engine
            does not know.
    """

    parent_store: ParentStore
    token_counter: TokenCounter
    make_anchor: Callable[[Chunk], CitationAnchor]
    config: EvidenceConfig

    def build(
        self,
        namespace: Namespace,
        query: str,
        ranked: Sequence[ScoredChunk],
        *,
        candidates: Sequence[ScoredChunk],
        dense: Sequence[ScoredChunk],
    ) -> EvidencePack:
        """Keep the best chunks, in the order given.

        Chunks with the same parent share one entry. A chunk whose parent is missing or over
        the budget is shown alone. The first chunk that does not fit ends the pack, so a worse
        one never takes its place. The pack is empty if not even the best chunk fits.

        Args:
            namespace: Namespace of the chunks.
            query: Question the evidence is for.
            ranked: Selected chunks, best first, with the scores of the reranker.
            candidates: Chunks before reranking. They include every ranked one.
            dense: Results of the dense search, for the similarity of each chunk.
        """
        parents = self.parent_store.get_many(namespace, [hit.chunk.parent_id for hit in ranked])
        kept: list[ScoredChunk] = []
        passages: list[str] = []
        tokens = 0
        truncated = False
        for hit in ranked:
            if len(kept) == self.config.max_evidence:
                break
            parent = parents.get(hit.chunk.parent_id)
            texts = [parent.text, hit.chunk.text] if parent else [hit.chunk.text]
            if any(text in passages for text in texts):
                continue
            for text in texts:
                needed = self.token_counter.count(_context([*passages, text]))
                if needed <= self.config.max_tokens:
                    break
            else:
                truncated = True
                break
            kept.append(hit)
            passages.append(text)
            tokens = needed

        similarity = {hit.chunk.id: hit.score for hit in dense}
        position = {hit.chunk.id: index for index, hit in enumerate(candidates)}
        chunks = [
            EvidenceChunk(
                chunk_id=hit.chunk.id,
                text=hit.chunk.text,
                score=min(max(similarity.get(hit.chunk.id, 0.0), 0.0), 1.0),
                rerank_score=hit.score,
                anchor=self.make_anchor(hit.chunk),
            )
            for hit in kept
        ]
        return EvidencePack(
            query=query,
            chunks=chunks,
            total_candidates=len(candidates),
            ordering=[position[hit.chunk.id] for hit in kept],
            deduped_passages=passages,
            total_tokens_estimate=tokens,
            truncated=truncated,
            sources=list(dict.fromkeys(chunk.anchor.doc_name for chunk in chunks)),
        )


def _context(passages: list[str]) -> str:
    """Return the text the model will read, as the pack itself formats it."""
    return EvidencePack(
        query="", chunks=[], total_candidates=0, ordering=[], deduped_passages=passages
    ).context_block()
