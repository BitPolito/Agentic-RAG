"""Ingest three documents, search them and answer with citations, using only in-memory fakes.

Run it with `uv run python examples/toy_pipeline.py`. It needs no model and no network.
"""

from collections.abc import Mapping

from agentic_rag.adapters.memory import (
    EchoLLM,
    HashEmbedder,
    InMemoryLexicalIndex,
    InMemoryParentStore,
    InMemoryVectorStore,
    PassthroughReranker,
    WhitespaceTokenCounter,
)
from agentic_rag.config import RetrievalConfig
from agentic_rag.types import (
    BlockKind,
    Chunk,
    CitationAnchor,
    EvidenceChunk,
    EvidencePack,
    Message,
    ParentChunk,
    ScoredChunk,
)

NAMESPACE = "toy"

DOCUMENTS = {
    "wallets.md": """# Wallets

A wallet stores private keys and signs transactions with them.

A seed phrase of twelve or more words can restore a lost wallet on another device.""",
    "blocks.md": """# Blocks

The header of each block contains the hash of the previous one, which links them in a chain.

A block also contains a list of transactions.""",
    "mining.md": """# Mining

Miners look for a nonce that makes the header hash low enough.

Every transaction pays the miner a fee, and the fees grow when blocks are full.""",
}


class ToyPipeline:
    """Hybrid retrieval in its simplest form. The real one belongs in `agentic_rag.retrieval`."""

    def __init__(self) -> None:
        """Wire the fakes together."""
        self.config = RetrievalConfig()
        self.embedder = HashEmbedder()
        self.counter = WhitespaceTokenCounter()
        self.vectors = InMemoryVectorStore()
        self.lexical = InMemoryLexicalIndex()
        self.parents = InMemoryParentStore()
        self.reranker = PassthroughReranker()
        self.llm = EchoLLM()

    def ingest(self, documents: Mapping[str, str]) -> None:
        """Index every paragraph, with its whole document as the parent."""
        for name, text in documents.items():
            title, *paragraphs = text.split("\n\n")
            section = title.removeprefix("# ")
            parent = ParentChunk(
                id=name, doc_id=name, namespace=NAMESPACE, text=text, section=section
            )
            chunks = [
                Chunk(
                    id=f"{name}#{number}",
                    parent_id=parent.id,
                    doc_id=name,
                    namespace=NAMESPACE,
                    text=paragraph,
                    kind=BlockKind.PARAGRAPH,
                    section=section,
                    token_count=self.counter.count(paragraph),
                )
                for number, paragraph in enumerate(paragraphs, start=1)
            ]
            vectors = self.embedder.embed_passages([chunk.text for chunk in chunks])
            self.parents.replace(NAMESPACE, name, [parent])
            self.vectors.replace(NAMESPACE, name, chunks, vectors)
            self.lexical.replace(NAMESPACE, name, chunks)

    def retrieve(self, question: str) -> EvidencePack:
        """Search, fuse, rerank, and keep the best chunk of each document."""
        k = self.config.retrieve_k
        dense = self.vectors.search(NAMESPACE, self.embedder.embed_query(question), k)
        lexical = self.lexical.search(NAMESPACE, question, k)
        candidates = self.fuse(dense, lexical)

        best: dict[str, ScoredChunk] = {}
        for hit in self.reranker.rerank(question, candidates):
            best.setdefault(hit.chunk.parent_id, hit)
        selected = list(best.values())[: self.config.top_k]

        parents = self.parents.get_many(NAMESPACE, [hit.chunk.parent_id for hit in selected])
        passages = [parents[hit.chunk.parent_id].text for hit in selected]
        similarity = {hit.chunk.id: hit.score for hit in dense}
        position = {hit.chunk.id: index for index, hit in enumerate(candidates)}
        return EvidencePack(
            query=question,
            chunks=[
                EvidenceChunk(
                    chunk_id=hit.chunk.id,
                    text=hit.chunk.text,
                    score=similarity.get(hit.chunk.id, 0.0),
                    rerank_score=hit.score,
                    anchor=CitationAnchor(
                        doc_id=hit.chunk.doc_id,
                        doc_name=hit.chunk.doc_id,
                        citation_label=f"paragraph {hit.chunk.id.split('#')[1]}",
                        section=hit.chunk.section,
                        chunk_id=hit.chunk.id,
                        kind=hit.chunk.kind,
                    ),
                )
                for hit in selected
            ],
            total_candidates=len(candidates),
            ordering=[position[hit.chunk.id] for hit in selected],
            deduped_passages=passages,
            total_tokens_estimate=sum(self.counter.count(passage) for passage in passages),
            sources=[hit.chunk.doc_id for hit in selected],
        )

    def fuse(self, dense: list[ScoredChunk], lexical: list[ScoredChunk]) -> list[ScoredChunk]:
        """Add the weighted scores of both searches, best first."""
        # Lexical scores have no fixed scale, so the best one becomes 1.
        top = max((hit.score for hit in lexical), default=1.0)
        scores = {hit.chunk.id: self.config.dense_weight * hit.score for hit in dense}
        for hit in lexical:
            weighted = self.config.lexical_weight * hit.score / top
            scores[hit.chunk.id] = scores.get(hit.chunk.id, 0.0) + weighted
        chunks = {hit.chunk.id: hit.chunk for hit in [*dense, *lexical]}
        fused = [ScoredChunk(chunks[chunk_id], score) for chunk_id, score in scores.items()]
        return sorted(fused, key=lambda hit: hit.score, reverse=True)

    def answer(self, pack: EvidencePack) -> str:
        """Ask the LLM to answer from the evidence."""
        return self.llm.generate(
            [
                Message("system", "Answer from the evidence and cite it as [ref_N]."),
                Message("user", pack.context_block()),
                Message("user", pack.query),
            ]
        )


def main() -> None:
    """Answer one question and list the sources."""
    pipeline = ToyPipeline()
    pipeline.ingest(DOCUMENTS)
    pack = pipeline.retrieve("How do I restore a lost wallet?")
    print(f"Question: {pack.query}\n\n{pipeline.answer(pack)}\n\nSources:")
    for number, chunk in enumerate(pack.chunks, start=1):
        print(f"[ref_{number}] {chunk.anchor.doc_name}, {chunk.anchor.citation_label}")


if __name__ == "__main__":
    main()
