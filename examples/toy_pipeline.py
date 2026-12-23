"""Ingest three documents, search them and answer with citations, using no external service.

Run it with `uv run python examples/toy_pipeline.py`. It needs no model and no network.
"""

from collections.abc import Mapping

from agentic_rag.adapters.lexical.bm25 import BM25Index
from agentic_rag.adapters.memory import (
    EchoLLM,
    HashEmbedder,
    InMemoryParentStore,
    InMemoryVectorStore,
    PassthroughReranker,
    WhitespaceTokenCounter,
)
from agentic_rag.config import EvidenceConfig, RetrievalConfig
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.types import (
    BlockKind,
    Chunk,
    CitationAnchor,
    EvidencePack,
    Message,
    ParentChunk,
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


def make_anchor(chunk: Chunk) -> CitationAnchor:
    """Name the document and the paragraph that readers see."""
    return CitationAnchor(
        doc_id=chunk.doc_id,
        doc_name=chunk.doc_id,
        citation_label=f"paragraph {chunk.id.split('#')[1]}",
        section=chunk.section,
        chunk_id=chunk.id,
        kind=chunk.kind,
    )


class ToyPipeline:
    """The real retrieval on in-memory backends, with a simple way to fill them."""

    def __init__(self) -> None:
        """Wire the fakes together."""
        self.embedder = HashEmbedder()
        self.counter = WhitespaceTokenCounter()
        self.vectors = InMemoryVectorStore()
        self.lexical = BM25Index()
        self.parents = InMemoryParentStore()
        self.llm = EchoLLM()
        self.retriever = HybridRetriever(
            embedder=self.embedder,
            vector_store=self.vectors,
            lexical_index=self.lexical,
            reranker=PassthroughReranker(),
            parent_store=self.parents,
            evidence_builder=EvidencePackBuilder(self.counter, make_anchor, EvidenceConfig()),
            config=RetrievalConfig(),
        )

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
        """Find the evidence. Nothing here can fail, so there are no warnings to show."""
        return self.retriever.retrieve(NAMESPACE, question).pack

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
