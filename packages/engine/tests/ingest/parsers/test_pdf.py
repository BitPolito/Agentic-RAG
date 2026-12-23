from pathlib import Path

import pymupdf
import pytest
from agentic_rag.ingest.parsers.base import UnreadableDocument
from agentic_rag.ingest.parsers.pdf import PdfParser
from agentic_rag.types import BlockKind


def sample_pdf() -> pymupdf.Document:
    """Four pages: a heading with text, a blank page, an image, more text."""
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Keys", fontsize=24)
    page.insert_text((72, 120), "A private key is a number.")
    pdf.new_page()
    image = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 200, 200))
    image.clear_with(120)
    pdf.new_page().insert_image((72, 72, 272, 272), pixmap=image)
    pdf.new_page().insert_text((72, 120), "Blocks are ten minutes apart.")
    return pdf


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    path = tmp_path / "sample.pdf"
    sample_pdf().save(path)
    return path


def test_page_count_is_the_number_of_pages_in_the_file(sample: Path) -> None:
    # Academy's parser reports the page count of the file, blank pages included.
    assert PdfParser().parse(sample).metadata["page_count"] == 4


def test_every_block_carries_its_page_number(sample: Path) -> None:
    blocks = PdfParser().parse(sample).blocks

    assert [(block.kind, block.page, block.slide) for block in blocks] == [
        (BlockKind.PARAGRAPH, 1, None),
        (BlockKind.PARAGRAPH, 4, None),
    ]
    assert blocks[0].text == "# Keys \n\nA private key is a number."
    assert blocks[1].text == "Blocks are ten minutes apart."


def test_pages_without_text_are_reported(sample: Path) -> None:
    assert PdfParser().parse(sample).metadata["warnings"] == [
        "page 2 has no extractable text",
        "page 3 has no extractable text",
    ]


def test_document_describes_its_source_by_name_only(sample: Path) -> None:
    document = PdfParser().parse(sample)

    assert document.source_name == "sample.pdf"
    assert document.mime_type == "application/pdf"
    assert str(sample.parent) not in document.model_dump_json()


def test_damaged_file_that_can_be_repaired_is_reported(sample: Path) -> None:
    content = sample.read_bytes()
    sample.write_bytes(content[: len(content) // 3])

    warnings = PdfParser().parse(sample).metadata["warnings"]

    assert isinstance(warnings, list)
    assert "the file is damaged and was repaired, so text may be missing" in warnings


@pytest.mark.parametrize("content", [b"", b"not a pdf", b"%PDF-1.7\n"])
def test_corrupt_file_raises_a_readable_error(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(content)

    with pytest.raises(UnreadableDocument) as error:
        PdfParser().parse(path)

    assert str(error.value) == "broken.pdf: the file is empty or not a valid PDF"


def test_password_protected_file_raises_a_readable_error(tmp_path: Path) -> None:
    path = tmp_path / "locked.pdf"
    sample_pdf().save(
        path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="reader", owner_pw="owner"
    )

    with pytest.raises(UnreadableDocument) as error:
        PdfParser().parse(path)

    assert str(error.value) == "locked.pdf: the file is password-protected"


@pytest.mark.parametrize("kids", [b"", b"2 0 R"], ids=["no pages", "a loop"])
def test_damaged_page_tree_raises_a_readable_error(tmp_path: Path, kids: bytes) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(
        b"%PDF-1.4\n1 0 obj\n<</Type/Catalog/Pages 2 0 R>>\nendobj\n"
        b"2 0 obj\n<</Type/Pages/Count 1/Kids[" + kids + b"]>>\nendobj\n"
        b"trailer\n<</Root 1 0 R>>\n%%EOF"
    )

    with pytest.raises(UnreadableDocument, match=r"^broken\.pdf: the file is "):
        PdfParser().parse(path)


def test_only_links_to_web_pages_and_email_addresses_are_kept(tmp_path: Path) -> None:
    targets = {
        "Web page": "HTTPS://example.org/a",
        "Email": "mailto:a@example.org",
        "Program": "javascript:run(1)",
        "[1] Data": "data:text/html,x",
        "Local file": "app:/notes",
    }
    pdf = pymupdf.open()
    page = pdf.new_page()
    for number, (text, uri) in enumerate(targets.items()):
        top = 72 + 60 * number
        page.insert_text((72, top + 12), text)
        area = pymupdf.Rect(72, top, 72 + pymupdf.get_text_length(text), top + 16)
        page.insert_link({"kind": pymupdf.LINK_URI, "from": area, "uri": uri})
    path = tmp_path / "links.pdf"
    pdf.save(path)

    (block,) = PdfParser().parse(path).blocks

    assert "[Web page](HTTPS://example.org/a)" in block.text
    assert "[Email](mailto:a@example.org)" in block.text
    assert block.text.count("](") == 2
    for text in ("Program", "[1] Data", "Local file"):
        assert text in block.text
    for word in ("run", "data:", "app:"):
        assert word not in block.text
