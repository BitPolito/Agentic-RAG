"""From a question to an EvidencePack."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from agentic_rag.config import RetrievalConfig
from agentic_rag.errors import AgenticRagError, BackendUnavailable, IndexNotFound
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.ports import Embedder, LexicalIndex, ParentStore, Reranker, VectorStore
from agentic_rag.retrieval.compressor import Compressor
from agentic_rag.retrieval.fusion import fuse
from agentic_rag.retrieval.mmr import select_diverse
from agentic_rag.types import EvidencePack, Namespace, ParentChunk, ScoredChunk, Vector


class _QuestionTooLong(AgenticRagError):
    """The embedder does not accept the question, but its words can still be searched."""


@dataclass(frozen=True)
class RetrievalResult:
    """The evidence for a question, and what went wrong while looking for it.

    Attributes:
        warnings: For the logs of the application. They quote the errors of the backends, which
            can name hosts and files, so do not show them to the end user.
    """

    pack: EvidencePack
    warnings: list[str]


@dataclass(frozen=True)
class HybridRetriever:
    """Searches by meaning and by words, then keeps the best chunks that differ.

    One search is enough to answer, and every other step only improves the result. When one of
    them is unavailable the retrieval goes on, with a warning.

    Attributes:
        transform: Changes the question for the dense search, such as `Hyde` or `Rewrite`.
        compressor: Shortens the evidence.
        warnings: Added to every result, such as those of `load_reranker`.
    """

    embedder: Embedder
    vector_store: VectorStore
    lexical_index: LexicalIndex
    reranker: Reranker
    parent_store: ParentStore
    evidence_builder: EvidencePackBuilder
    config: RetrievalConfig
    transform: Callable[[str], str] | None = None
    compressor: Compressor | None = None
    warnings: Sequence[str] = ()

    def retrieve(self, namespace: Namespace, question: str) -> RetrievalResult:
        """Find the evidence for a question. The pack is empty if nothing matches.

        A question longer than the embedder accepts is searched only by its words.

        Raises:
            BackendUnavailable: If both searches failed and a retry may work.
            IndexNotFound: If neither index has the namespace.
        """
        warnings = list(self.warnings)
        dense, lexical = self._search(namespace, question, warnings)
        candidates = fuse(dense, lexical, self.config)

        reranked = True
        try:
            ranked = self.reranker.rerank(question, candidates)
        except BackendUnavailable as error:
            warnings.append(f"results are not reranked: {_describe(error)}")
            reranked = False
            # The scores of RRF are too close to each other to be weighed against similarity.
            ranked = [ScoredChunk(hit.chunk, 1 / rank) for rank, hit in enumerate(candidates, 1)]

        try:
            selected = select_diverse(ranked, self.embedder, self.config)
        except BackendUnavailable as error:
            warnings.append(f"results may repeat each other: {_describe(error)}")
            selected = ranked[: self.config.top_k]

        if not reranked:
            selected = [ScoredChunk(hit.chunk, 0.0) for hit in selected]
        parents = self._parents(namespace, selected, warnings)
        pack = self.evidence_builder.build(
            question, selected, parents, candidates=candidates, dense=dense
        )
        if self.compressor:
            try:
                pack = self.compressor.compress(pack)
            except AgenticRagError as error:
                warnings.append(f"the evidence is not compressed: {_describe(error)}")
        return RetrievalResult(pack, warnings)

    def _search(
        self, namespace: Namespace, question: str, warnings: list[str]
    ) -> tuple[list[ScoredChunk], list[ScoredChunk]]:
        k = self.config.retrieve_k
        dense: list[ScoredChunk] = []
        failure: BackendUnavailable | IndexNotFound | _QuestionTooLong | None = None
        try:
            dense = self.vector_store.search(namespace, self._embed(question, warnings), k)
        except (BackendUnavailable, IndexNotFound, _QuestionTooLong) as error:
            warnings.append(f"dense search skipped: {_describe(error)}")
            failure = error
        try:
            return dense, self.lexical_index.search(namespace, question, k)
        except (BackendUnavailable, IndexNotFound) as error:
            if failure is None:
                warnings.append(f"lexical search skipped: {_describe(error)}")
                return dense, []
            # An outage says more than a missing index: a retry may work.
            if isinstance(failure, BackendUnavailable):
                raise failure from error
            raise error from failure

    def _embed(self, question: str, warnings: list[str]) -> Vector:
        if self.transform:
            try:
                transformed = self.transform(question)
            except AgenticRagError as error:
                warnings.append(f"the question is not transformed: {_describe(error)}")
            else:
                try:
                    return self.embedder.embed_query(transformed)
                except ValueError as error:  # the model wrote more than the embedder accepts
                    warnings.append(f"the question is not transformed: {error}")
        try:
            return self.embedder.embed_query(question)
        except ValueError as error:
            raise _QuestionTooLong(str(error), backend="embedder") from error

    def _parents(
        self, namespace: Namespace, hits: Sequence[ScoredChunk], warnings: list[str]
    ) -> Mapping[str, ParentChunk]:
        ids = list(dict.fromkeys(hit.chunk.parent_id for hit in hits))
        try:
            parents = self.parent_store.get_many(namespace, ids)
        except BackendUnavailable as error:
            warnings.append(f"chunks are shown without the text around them: {_describe(error)}")
            return {}
        if missing := [parent_id for parent_id in ids if parent_id not in parents]:
            warnings.append(f"parents not found: {', '.join(missing)}")
        other = {
            hit.chunk.parent_id: hit.chunk.doc_id
            for hit in hits
            if hit.chunk.parent_id in parents
            and hit.chunk.text not in parents[hit.chunk.parent_id].text
        }
        if other:
            documents = ", ".join(dict.fromkeys(other.values()))
            warnings.append(
                f"chunks and parents are from different versions, ingest again: {documents}"
            )
        return {id_: parent for id_, parent in parents.items() if id_ not in other}


def _describe(error: AgenticRagError) -> str:
    return f"{error.backend}: {error}"
