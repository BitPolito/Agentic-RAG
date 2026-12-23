"""The `arag-code` command. Needs the `cli` extra."""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from agentic_rag.adapters.lexical.json_index import JsonBM25Index
from agentic_rag.adapters.memory import WhitespaceTokenCounter
from agentic_rag.config import EngineConfig
from agentic_rag.errors import AgenticRagError
from agentic_rag.types import Namespace, ScoredChunk
from pydantic import TypeAdapter, ValidationError

from agentic_rag_code.adapters.sqlite import SqliteCodeGraphStore, SqliteRecord
from agentic_rag_code.chunking import code_anchor
from agentic_rag_code.indexer import RepositoryIndexer
from agentic_rag_code.types import EdgeType

_DIRECTIONS: tuple[tuple[Literal["out", "in"], str], ...] = (("out", "->"), ("in", "<-"))
_MAX_NEIGHBORS = 10

_ABOUT = """Index the code of a repository and search it.

The search is by words and by the graph of the code. Search by meaning is off, because there is
no vector store yet that keeps its vectors when the command ends."""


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
        help="print the best symbols and their neighbours",
        description="Print the best symbols. Under each, '-> calls x' means that it calls x, "
        "and '<- calls x' that x calls it.",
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
    arguments = parser.parse_args(argv)
    try:
        config = EngineConfig()
        if arguments.command == "index":
            _index(arguments.repo_path, arguments.namespace, arguments.index_dir, config)
        else:
            _query(arguments.question, arguments.namespace, arguments.index_dir, config)
    except AgenticRagError as error:
        return _fail(f"{error.backend}: {error}")
    except (OSError, ValueError) as error:
        return _fail(str(error))
    except KeyboardInterrupt:
        _fail("interrupted, the next `index` continues from here")
        return 130
    return 0


def _index(root: Path, namespace: Namespace, directory: Path, config: EngineConfig) -> None:
    try:
        from agentic_rag.adapters.sql.parent_store import METADATA, SqlParentStore
        from sqlalchemy import URL, create_engine
    except ImportError as error:
        raise ValueError("indexing needs the `cli` extra of agentic-rag-code") from error

    root = root.resolve(strict=True)
    # The index has the text of the code, which can be private.
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite", database=str(directory / "parents.db")))
    METADATA.create_all(engine)
    start = time.perf_counter()
    report = RepositoryIndexer(
        lexical_index=JsonBM25Index(directory / "lexical"),
        parent_store=SqlParentStore(engine),
        graph_store=SqliteCodeGraphStore(directory / "graph.db"),
        token_counter=WhitespaceTokenCounter(),
        max_tokens=config.chunking.child_max_tokens,
        record=SqliteRecord(directory / f"{namespace}.files.db"),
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
        limit = config.chunking.child_max_tokens
        print(f"{report.cut} files have statements over {limit} words, cut into several chunks")


def _query(question: str, namespace: Namespace, directory: Path, config: EngineConfig) -> None:
    hits = JsonBM25Index(directory / "lexical").search(
        namespace, question, config.retrieval.retrieve_k
    )
    graph = SqliteCodeGraphStore(directory / "graph.db")
    best: dict[str, ScoredChunk] = {}
    for hit in hits:
        best.setdefault(hit.chunk.parent_id, hit)
    if not best:
        print("nothing found")
    for symbol_id, hit in list(best.items())[: config.retrieval.top_k]:
        print(_printable(f"{symbol_id}  {code_anchor(hit.chunk).citation_label}"))
        for direction, arrow in _DIRECTIONS:
            for edge_type in EdgeType:
                found = graph.neighbors(namespace, symbol_id, {edge_type}, direction=direction)
                for symbol in found[:_MAX_NEIGHBORS]:
                    lines = f"{symbol.path}:{symbol.line_start}-{symbol.line_end}"
                    print(_printable(f"  {arrow} {edge_type} {symbol.id}  {lines}"))
                if len(found) > _MAX_NEIGHBORS:
                    print(f"  {arrow} {edge_type} {len(found) - _MAX_NEIGHBORS} more")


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
