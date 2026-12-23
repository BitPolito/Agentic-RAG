"""Rerankers. Each model module needs its own extra, so import it explicitly."""

from pathlib import Path

from agentic_rag.adapters.memory import PassthroughReranker
from agentic_rag.errors import BackendUnavailable
from agentic_rag.ports import Reranker


def load_reranker(flashrank_cache: Path) -> tuple[Reranker, list[str]]:
    """Load flashrank, else the cross-encoder, else a reranker that keeps the order.

    Returns:
        The reranker, and one warning for each choice that was not available. Show them with
        the results: nothing in the results themselves tells which reranker ran.
    """
    warnings: list[str] = []
    try:
        from agentic_rag.adapters.rerank.flashrank import FlashrankReranker

        return FlashrankReranker(flashrank_cache), warnings
    except (ImportError, BackendUnavailable) as error:
        warnings.append(f"flashrank is not available: {error}")
    try:
        from agentic_rag.adapters.rerank.cross_encoder import CrossEncoderReranker

        return CrossEncoderReranker(), warnings
    except (ImportError, BackendUnavailable) as error:
        warnings.append(f"the cross-encoder is not available: {error}")
    warnings.append("results are not reranked")
    return PassthroughReranker(), warnings
