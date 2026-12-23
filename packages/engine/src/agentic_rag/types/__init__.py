"""Domain-neutral data model: documents, chunks, citations and evidence."""

from agentic_rag.types.chunk import Chunk, ParentChunk
from agentic_rag.types.document import Block, BlockKind, Document, Namespace
from agentic_rag.types.evidence import CitationAnchor, EvidenceChunk, EvidencePack
from agentic_rag.types.generation import GenerationOptions, Message
from agentic_rag.types.ingest import IngestResult, SectionNode
from agentic_rag.types.retrieval import ScoredChunk, Vector

__all__ = [
    "Block",
    "BlockKind",
    "Chunk",
    "CitationAnchor",
    "Document",
    "EvidenceChunk",
    "EvidencePack",
    "GenerationOptions",
    "IngestResult",
    "Message",
    "Namespace",
    "ParentChunk",
    "ScoredChunk",
    "SectionNode",
    "Vector",
]
