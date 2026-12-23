"""Limits of the parsers, and Office files whose directory is wrong about their content."""

import tracemalloc
import zlib
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_BZIP2, ZIP_DEFLATED, ZipFile

import pymupdf
import pytest
from agentic_rag.config import ParsingConfig
from agentic_rag.ingest.parsers.base import Parser, UnreadableDocument
from agentic_rag.ingest.parsers.docx import DocxParser
from agentic_rag.ingest.parsers.pdf import PdfParser
from agentic_rag.ingest.parsers.pptx import PptxParser
from docx import Document as new_docx
from pptx import Presentation


def write_docx(path: Path) -> Path:
    docx = new_docx()
    docx.add_paragraph("Keys sign payments.")
    docx.save(str(path))
    return path


def write_pptx(path: Path, slides: int = 2) -> Path:
    deck = Presentation()
    for number in range(slides):
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.shapes.title.text = f"Slide {number}"
    deck.save(str(path))
    return path


def write_pdf(path: Path) -> Path:
    pdf = pymupdf.open()
    for _ in range(2):
        pdf.new_page().insert_text((72, 72), "Keys sign payments.")
    pdf.save(path)
    return path


def error_of(parser: Parser, path: Path) -> str:
    with pytest.raises(UnreadableDocument) as error:
        parser.parse(path)
    return str(error.value)


def test_a_file_that_unpacks_to_more_than_the_limit_is_refused(tmp_path: Path) -> None:
    path = write_docx(tmp_path / "notes.docx")
    with ZipFile(path, "a", ZIP_DEFLATED) as archive:
        archive.writestr("word/media/image.png", bytes(1_000_000))
    parser = DocxParser(ParsingConfig(max_unpacked_mb=1))

    assert error_of(parser, path) == "notes.docx: the file unpacks to more than the 1 MB allowed"
    assert DocxParser(ParsingConfig(max_unpacked_mb=2)).parse(path).blocks


def test_a_file_with_too_many_parts_is_refused(tmp_path: Path) -> None:
    path = write_pptx(tmp_path / "deck.pptx")
    with ZipFile(path) as archive:
        parts = len(archive.namelist())

    assert PptxParser(ParsingConfig(max_parts=parts)).parse(path).blocks
    assert error_of(PptxParser(ParsingConfig(max_parts=parts - 1)), path) == (
        f"deck.pptx: the file has {parts} parts, more than the {parts - 1} allowed"
    )


def test_a_part_larger_than_its_declared_size_is_not_unpacked(tmp_path: Path) -> None:
    path = write_docx(tmp_path / "notes.docx")
    with ZipFile(path, "a", ZIP_DEFLATED) as archive:
        archive.writestr("word/media/image.png", bytes(50_000_000))
        part = archive.getinfo("word/media/image.png")
        part.file_size = 1
        part.CRC = zlib.crc32(bytes(1))

    tracemalloc.start()
    message = error_of(DocxParser(), path)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert message.startswith("notes.docx: ")
    assert peak < 10_000_000


def test_a_part_smaller_than_its_declared_size_is_refused(tmp_path: Path) -> None:
    path = write_docx(tmp_path / "notes.docx")
    with ZipFile(path, "a", ZIP_DEFLATED) as archive:
        archive.writestr("word/media/image.png", b"image")
        archive.getinfo("word/media/image.png").file_size = 100

    assert "the size of a part is not the one" in error_of(DocxParser(), path)


def test_a_compression_that_office_does_not_use_is_refused(tmp_path: Path) -> None:
    path = write_docx(tmp_path / "notes.docx")
    with ZipFile(path, "a", ZIP_BZIP2) as archive:
        archive.writestr("word/media/image.png", b"image")

    assert error_of(DocxParser(), path) == (
        "notes.docx: the file uses a compression that Office does not"
    )


def test_a_file_with_too_many_pages_or_slides_is_refused(tmp_path: Path) -> None:
    limits = ParsingConfig(max_pages=1)
    pdf = write_pdf(tmp_path / "blocks.pdf")
    deck = write_pptx(tmp_path / "deck.pptx")

    assert error_of(PdfParser(limits), pdf) == (
        "blocks.pdf: the file has 2 pages, more than the 1 allowed"
    )
    assert error_of(PptxParser(limits), deck) == (
        "deck.pptx: the file has 2 slides, more than the 1 allowed"
    )
    assert len(PdfParser(ParsingConfig(max_pages=2)).parse(pdf).blocks) == 2
    assert len(PptxParser(ParsingConfig(max_pages=2)).parse(deck).blocks) == 2


def test_a_slide_listed_twice_is_refused(tmp_path: Path) -> None:
    deck = Presentation(str(write_pptx(tmp_path / "deck.pptx")))
    first, second = deck.slides._sldIdLst.sldId_lst
    second.rId = first.rId
    content = BytesIO()
    deck.save(content)
    path = tmp_path / "deck.pptx"
    path.write_bytes(content.getvalue())

    assert error_of(PptxParser(), path) == "deck.pptx: the file lists a slide more than once"
