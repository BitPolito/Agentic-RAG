"""Protocol definitions for every swappable backend.

ADR-0005 fixes the signatures; changing one needs a new ADR. Every method is synchronous
and must be safe to call from several threads.
"""

from agentic_rag.ports.cache import Cache
from agentic_rag.ports.embedder import Embedder
from agentic_rag.ports.lexical_index import LexicalIndex
from agentic_rag.ports.llm import LLM
from agentic_rag.ports.parent_store import ParentStore
from agentic_rag.ports.reranker import Reranker
from agentic_rag.ports.token_counter import TokenCounter
from agentic_rag.ports.vector_store import VectorStore

__all__ = [
    "LLM",
    "Cache",
    "Embedder",
    "LexicalIndex",
    "ParentStore",
    "Reranker",
    "TokenCounter",
    "VectorStore",
]
