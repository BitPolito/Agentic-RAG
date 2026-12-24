"""The `arag-code` command. Needs the `cli` extra."""

import argparse
import sys
import time
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Protocol, TypeAlias

from agentic_rag.adapters.lexical.json_index import JsonBM25Index
from agentic_rag.adapters.memory import (
    HashEmbedder,
    InMemoryVectorStore,
    PassthroughReranker,
    WhitespaceTokenCounter,
)
from agentic_rag.config import EngineConfig
from agentic_rag.errors import AgenticRagError, IndexNotFound
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.ports import Embedder, ParentStore, TokenCounter, VectorStore
from agentic_rag.types import Namespace, ScoredChunk, Vector
from pydantic import TypeAdapter, ValidationError

from agentic_rag_code.adapters.sqlite import SqliteCodeGraphStore, SqliteRecord
from agentic_rag_code.chunking import code_anchor
from agentic_rag_code.indexer import RepositoryIndexer
from agentic_rag_code.retriever import CodeRetriever
from agentic_rag_code.tokenizer import tokenize_code

_ABOUT = """Index the code of a repository and search it.

The search is by words and by the graph of the code. With --semantic it is also by meaning, with a
model that runs on this computer. Its index is apart from the other one, so give the option to both
commands."""

# The best of those that the engine loads as they are, in the comparison of issue #170.
MODEL = "Alibaba-NLP/gte-modernbert-base"


class _Model(Embedder, TokenCounter, Protocol):
    """An embedder that counts its own tokens."""


_Dense: TypeAlias = tuple[_Model, VectorStore]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its exit code."""
    parser = argparse.ArgumentParser(
        prog="arag-code", description=_ABOUT, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="index a repository, or update its index")
    index.add_argument("repo_path", type=Path)
    query = commands.add_parser(
        "query",
        help="print the best symbols, then what they call and what calls them",
        description="Print the best symbols, then, with an indent, what they call and what "
        "calls them.",
    )
    query.add_argument("question")
    for command in (index, query):
        command.add_argument("--namespace", required=True, type=_namespace)
        command.add_argument(
            "--index-dir",
            type=Path,
            default=Path.home() / ".cache" / "arag-code",
            help="where the indexes are kept (default: %(default)s)",
        )
        command.add_argument(
            "--semantic",
            action="store_true",
            help=f"search by meaning too, with {MODEL}, downloaded the first time. Without a GPU "
            "the first `index` can take minutes or hours. Needs the `semantic` extra",
        )
    arguments = parser.parse_args(argv)
    directory = arguments.index_dir
    try:
        config = EngineConfig()
        dense = None
        if arguments.semantic:
            # The vectors of another model would not match, so each model has its own folder.
            directory /= Path(MODEL).name
            dense = _dense(directory)
        if arguments.command == "index":
            _index(arguments.repo_path, arguments.namespace, directory, config, dense)
        else:
            _query(arguments.question, arguments.namespace, directory, config, dense)
    except AgenticRagError as error:
        return _fail(f"{error.backend}: {error}")
    except (OSError, ValueError) as error:
        return _fail(str(error))
    except KeyboardInterrupt:
        _fail("interrupted, the next `index` continues from here")
        return 130
    return 0


def _index(
    root: Path, namespace: Namespace, directory: Path, config: EngineConfig, dense: _Dense | None
) -> None:
    root = root.resolve(strict=True)
    limit, unit = config.chunking.child_max_tokens, "words"
    if dense:
        limit, unit = min(limit, dense[0].max_tokens), "tokens"
    start = time.perf_counter()
    report = RepositoryIndexer(
        lexical_index=JsonBM25Index(directory / "lexical", tokenizer=tokenize_code),
        parent_store=_parent_store(directory),
        graph_store=SqliteCodeGraphStore(directory / "graph.db"),
        token_counter=dense[0] if dense else WhitespaceTokenCounter(),
        max_tokens=limit,
        record=SqliteRecord(directory / f"{namespace}.files.db"),
        dense=dense,
    ).index(root, namespace)
    seconds = time.perf_counter() - start
    for warning in report.warnings:
        print(_printable(warning), file=sys.stderr)
    print(
        f"{report.files} files ({report.written} written, {report.removed} removed), "
        f"{report.symbols} symbols, {report.edges} edges ({report.unresolved} unresolved) "
        f"in {seconds:.1f} s"
    )
    if report.cut:
        print(f"{report.cut} files have statements over {limit} {unit}, cut into several chunks")


def _query(
    question: str,
    namespace: Namespace,
    directory: Path,
    config: EngineConfig,
    dense: _Dense | None,
) -> None:
    embedder, vector_store = dense or (HashEmbedder(max_tokens=sys.maxsize), _NoVectors())
    # Keeps the order of the search. To compare the results, a model would embed them again.
    settings = {"mmr_lambda": 1.0}
    if dense:
        # With the weights for text, the two searches together are worse than MODEL alone (#183).
        settings |= {"dense_weight": 0.95, "lexical_weight": 0.05}
    result = CodeRetriever(
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=JsonBM25Index(directory / "lexical", tokenizer=tokenize_code),
        reranker=PassthroughReranker(),
        parent_store=_parent_store(directory),
        evidence_builder=EvidencePackBuilder(
            WhitespaceTokenCounter(), code_anchor, config.evidence
        ),
        config=config.retrieval.model_copy(update=settings),
        graph=SqliteCodeGraphStore(directory / "graph.db"),
    ).retrieve(namespace, question)
    for warning in result.warnings:
        print(_printable(warning), file=sys.stderr)
    if result.pack.truncated:
        limit = config.evidence.max_tokens
        print(f"some results are left out, to stay under {limit} words", file=sys.stderr)
    if not result.pack.chunks:
        print("nothing found")
    for chunk in result.pack.chunks:
        indent = "  " if chunk.chunk_id == chunk.anchor.symbol else ""
        print(_printable(f"{indent}{chunk.anchor.symbol}  {chunk.anchor.citation_label}"))


def _dense(directory: Path) -> _Dense:
    try:
        from agentic_rag.adapters.local.embedder import SentenceTransformerEmbedder
        from agentic_rag.adapters.vector.sqlite import SqliteVectorStore
    except ImportError as error:
        raise ValueError("--semantic needs the `semantic` extra of agentic-rag-code") from error
    return SentenceTransformerEmbedder(MODEL), SqliteVectorStore(directory / "vectors.db")


def _parent_store(directory: Path) -> ParentStore:
    try:
        from agentic_rag.adapters.sql.parent_store import METADATA, SqlParentStore
        from sqlalchemy import URL, create_engine
    except ImportError as error:
        raise ValueError("this command needs the `cli` extra of agentic-rag-code") from error

    # The index has the text of the code, which can be private.
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite", database=str(directory / "parents.db")))
    METADATA.create_all(engine)
    return SqlParentStore(engine)


class _NoVectors(InMemoryVectorStore):
    """Takes the place of the vector store in a search by words only."""

    def search(
        self,
        namespace: Namespace,
        vector: Vector,
        k: int,
        *,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        raise IndexNotFound("this command searches by words only", backend="arag-code")


def _namespace(text: str) -> Namespace:
    try:
        return TypeAdapter(Namespace).validate_python(text)
    except ValidationError as error:
        raise argparse.ArgumentTypeError(
            "use lowercase letters, digits, '-' and '_', at most 64"
        ) from error


def _fail(message: str) -> int:
    print("\n".join(map(_printable, f"arag-code: {message}".split("\n"))), file=sys.stderr)
    return 1


def _printable(text: str) -> str:
    """Escape what could move the cursor, change colours or reverse the text of a terminal."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)
