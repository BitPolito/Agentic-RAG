"""The whole path with real files: ingest, retrieve, build the evidence, check the citations."""

import unicodedata
from functools import partial
from pathlib import Path

import pymupdf
import pytest
from agentic_rag.adapters.lexical.json_index import JsonBM25Index
from agentic_rag.adapters.memory import (
    HashEmbedder,
    InMemoryVectorStore,
    PassthroughReranker,
    WhitespaceTokenCounter,
)
from agentic_rag.adapters.sql.parent_store import METADATA, SqlParentStore
from agentic_rag.config import ChunkingConfig, EvidenceConfig, RetrievalConfig
from agentic_rag.errors import IndexNotFound
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.generation.citations import check_citations
from agentic_rag.ingest.chunking.parent_child import chunk_document
from agentic_rag.ingest.clean.boilerplate import clean_document
from agentic_rag.ingest.parsers.docx import DocxParser
from agentic_rag.ingest.parsers.pdf import PdfParser
from agentic_rag.ingest.parsers.pptx import PptxParser
from agentic_rag.ingest.parsers.registry import ParserRegistry
from agentic_rag.ingest.pipeline import IngestPipeline
from agentic_rag.ports import Embedder, TokenCounter
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.types import Chunk, CitationAnchor
from docx import Document as new_docx
from pptx import Presentation
from sqlalchemy import create_engine

EMBEDDER = HashEmbedder()
COUNTER = WhitespaceTokenCounter()


def write_files(folder: Path) -> list[Path]:
    """Write a DOCX with decomposed accents, a PPTX with two slides and a PDF with two pages."""
    docx = new_docx()
    docx.add_heading("Portafogli", 1)
    docx.add_paragraph(unicodedata.normalize("NFD", "La proprietà della chiave è di chi firma."))
    docx.save(str(folder / "chiavi.docx"))

    deck = Presentation()
    for title, body in (
        ("Mining", "Miners search for a nonce below the target."),
        ("Fees", "The fee pays the miner who includes the payment."),
    ):
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    deck.save(str(folder / "mining.pptx"))

    pdf = pymupdf.open()
    for text in ("Blocks are linked by hashes.", "Difficulty changes every two weeks."):
        pdf.new_page().insert_text((72, 120), text)
    pdf.save(folder / "blocks.pdf")
    return [folder / name for name in ("chiavi.docx", "mining.pptx", "blocks.pdf")]


def anchor(chunk: Chunk) -> CitationAnchor:
    return CitationAnchor(
        doc_id=chunk.doc_id,
        doc_name=chunk.doc_id,
        citation_label="",
        section=chunk.section,
        page=chunk.page,
        slide=chunk.slide,
        chunk_id=chunk.id,
        kind=chunk.kind,
    )


class Engine:
    """The engine of an application. A new one on the same folder is a restart."""

    def __init__(
        self,
        folder: Path,
        embedder: Embedder = EMBEDDER,
        counter: TokenCounter = COUNTER,
    ) -> None:
        database = create_engine(f"sqlite:///{folder / 'parents.db'}")
        METADATA.create_all(database)
        parsers = ParserRegistry()
        parsers.register(".docx", DocxParser())
        parsers.register(".pptx", PptxParser())
        parsers.register(".pdf", PdfParser())
        vectors = InMemoryVectorStore()
        words = JsonBM25Index(folder / "index")
        parents = SqlParentStore(database)
        self.pipeline = IngestPipeline(
            parsers=parsers,
            cleaner=clean_document,
            chunker=partial(chunk_document, config=ChunkingConfig()),
            embedder=embedder,
            vector_store=vectors,
            lexical_index=words,
            parent_store=parents,
            token_counter=counter,
        )
        self.retriever = HybridRetriever(
            embedder=embedder,
            vector_store=vectors,
            lexical_index=words,
            reranker=PassthroughReranker(),
            parent_store=parents,
            evidence_builder=EvidencePackBuilder(counter, anchor, EvidenceConfig()),
            config=RetrievalConfig(),
        )


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    engine = Engine(tmp_path)
    for path in write_files(tmp_path):
        engine.pipeline.ingest(path, "course", path.name)
    return engine


@pytest.mark.parametrize(
    ("question", "place", "quote"),
    [
        ("proprietà", ("chiavi.docx", "Portafogli", None, None), "chi firma"),
        ("Who gets the fee?", ("mining.pptx", "Fees", None, 2), "pays the miner"),
        ("How often does difficulty change?", ("blocks.pdf", None, 2, None), "two weeks"),
    ],
)
def test_the_first_citation_leads_to_the_place_in_the_file(
    engine: Engine, question: str, place: tuple[object, ...], quote: str
) -> None:
    result = engine.retriever.retrieve("course", question)
    checked = check_citations("As the source says [ref_1].", result.pack)

    source = checked.cited[0].anchor
    assert (source.doc_id, source.section, source.page, source.slide) == place
    assert quote in result.pack.deduped_passages[0]
    assert result.warnings == []


def test_another_namespace_sees_only_its_own_files(engine: Engine, tmp_path: Path) -> None:
    with pytest.raises(IndexNotFound):
        engine.retriever.retrieve("other", "fee")
    engine.pipeline.ingest(tmp_path / "blocks.pdf", "other", "blocks.pdf")

    assert engine.retriever.retrieve("other", "fee").pack.sources == ["blocks.pdf"]
    engine.pipeline.delete("other", "blocks.pdf")
    assert engine.retriever.retrieve("other", "difficulty").pack.chunks == []
    result = engine.retriever.retrieve("course", "difficulty")
    assert result.pack.sources[0] == "blocks.pdf"
    assert result.warnings == []


@pytest.mark.parametrize(
    ("question", "source", "page", "quote"),
    [
        ("difficulty", "blocks.pdf", 2, "two weeks"),
        # One code point for the accented letter, while the file has two.
        ("propriet\u00e0", "chiavi.docx", None, "chi firma"),
    ],
)
def test_saved_stores_still_answer_after_a_restart(
    engine: Engine, tmp_path: Path, question: str, source: str, page: int | None, quote: str
) -> None:
    result = Engine(tmp_path).retriever.retrieve("course", question)

    # The vectors were only in memory, and the result says so.
    assert result.warnings == ["dense search skipped: memory: namespace 'course' does not exist"]
    assert [(chunk.anchor.doc_id, chunk.anchor.page) for chunk in result.pack.chunks] == [
        (source, page)
    ]
    assert quote in result.pack.deduped_passages[0]
