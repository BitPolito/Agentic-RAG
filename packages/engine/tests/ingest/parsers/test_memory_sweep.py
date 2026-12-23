"""Temporary: what the limit of memory does to the parser of PDF files on Linux."""

import sys
import time
import warnings
from pathlib import Path

import pymupdf
import pytest
from agentic_rag.ingest.parsers.pdf import PdfParser
from agentic_rag.ingest.parsers.process import ProcessParser


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_sweep(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"
    pdf = pymupdf.open()
    image = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 9000, 9000))
    image.clear_with(120)
    for number in range(6):
        page = pdf.new_page()
        if number % 2:
            page.insert_image((72, 72, 500, 700), pixmap=image)
        for line in range(35):
            page.insert_text((72, 72 + 18 * line), f"Line {line}: keys sign payments.")
    pdf.save(path)
    expected = PdfParser().parse(path)
    rows = []
    for limit in range(950, 2050, 50):
        for _ in range(1):
            start = time.monotonic()
            try:
                same = ProcessParser(PdfParser(), 60, limit).parse(path) == expected
                outcome = f"same document: {same}"
            except Exception as error:
                outcome = f"{type(error).__name__}: {error}"
            rows.append(f"{limit} MB, {time.monotonic() - start:.1f} s: {outcome}")
    warnings.warn("\n" + "\n".join(rows), stacklevel=1)
