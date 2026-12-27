import pytest
from agentic_rag.adapters.lexical.bm25 import BM25Index
from agentic_rag.adapters.memory import (
    DictCache,
    EchoLLM,
    HashEmbedder,
    InMemoryLexicalIndex,
    InMemoryParentStore,
    InMemoryVectorStore,
    PassthroughReranker,
    WhitespaceTokenCounter,
)
from agentic_rag.errors import BackendUnavailable, LlmDisabled
from agentic_rag.ports import (
    LLM,
    Cache,
    Embedder,
    ParentStore,
    Reranker,
    TokenCounter,
    VectorStore,
)
from agentic_rag.testing.conformance import (
    CacheConformance,
    EmbedderConformance,
    LLMConformance,
    ParentStoreConformance,
    RerankerConformance,
    TokenCounterConformance,
    VectorStoreConformance,
)


class TestHashEmbedder(EmbedderConformance):
    @pytest.fixture(params=[8, 256])
    def embedder(self, request: pytest.FixtureRequest) -> Embedder:
        return HashEmbedder(dimension=request.param)


class TestInMemoryVectorStore(VectorStoreConformance):
    @pytest.fixture
    def store(self) -> VectorStore:
        return InMemoryVectorStore()


def test_the_lexical_index_in_memory_is_the_real_one() -> None:
    # The tests of BM25Index, conformance included, are in ../lexical/test_bm25.py.
    assert InMemoryLexicalIndex is BM25Index


class TestInMemoryParentStore(ParentStoreConformance):
    @pytest.fixture
    def store(self) -> ParentStore:
        return InMemoryParentStore()


class TestPassthroughReranker(RerankerConformance):
    @pytest.fixture
    def reranker(self) -> Reranker:
        return PassthroughReranker()


class TestEchoLLM(LLMConformance):
    @pytest.fixture
    def llm(self) -> LLM:
        return EchoLLM()

    @pytest.fixture
    def disabled_llm(self) -> LLM:
        return EchoLLM(error=LlmDisabled("no model", backend="memory"))

    @pytest.fixture
    def unavailable_llm(self) -> LLM:
        return EchoLLM(error=BackendUnavailable("timeout", backend="memory"))


class TestDictCache(CacheConformance):
    @pytest.fixture
    def cache(self) -> Cache:
        return DictCache()


class TestWhitespaceTokenCounter(TokenCounterConformance):
    @pytest.fixture
    def counter(self) -> TokenCounter:
        return WhitespaceTokenCounter()
