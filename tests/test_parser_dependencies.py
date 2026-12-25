"""Exercise the installed PDF reader and the image boundary with synthetic inputs."""

from io import BytesIO
from unittest.mock import Mock

from PIL import Image, ImageMath
import pytest
import pytesseract

from services import parser


def test_real_pdf_loader_preserves_text_and_page_citation():
    # Hand-build one page so the fixture is independent of the reader version.
    text = b"Compare the two methods and explain why the second one works."
    stream = b"BT /F1 12 Tf 30 700 Td (" + text + b") Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
    ]
    data = b"%PDF-1.4\n"
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (index, obj)
    xref = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n"
    data += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    data += b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref

    page, = parser._parse_sync(data, "lesson.pdf")
    assert page.page_content == text.decode()
    assert page.metadata["source"] == "lesson.pdf"
    assert page.metadata["total_pages"] == parser.pdf_page_number(page.metadata) == 1


@pytest.mark.parametrize(("mode", "kind"), [("I", "TIFF"), ("RGB", "PNG"), ("L", "JPEG")])
def test_ocr_backend_only_receives_grayscale_without_imagemath(monkeypatch, mode, kind):
    data = BytesIO()
    Image.new(mode, (2100, 42), 42).save(data, format=kind)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "test")
    engine = Mock(return_value="test text")
    monkeypatch.setattr(pytesseract, "image_to_string", engine)
    backend = parser.TesseractBackend()
    recognize = Mock(wraps=backend.recognize)
    monkeypatch.setattr(backend, "recognize", recognize)
    monkeypatch.setattr(parser, "_ocr_backend", backend)
    forbidden = Mock(side_effect=AssertionError("OCR must not evaluate pixel expressions"))
    monkeypatch.setattr(ImageMath, "lambda_eval", forbidden)
    monkeypatch.setattr(ImageMath, "unsafe_eval", forbidden)

    doc, = parser._parse_sync(data.getvalue(), f"page.{kind.lower()}")
    assert doc.page_content == "test text"
    recognize.assert_called_once()
    assert recognize.call_args.args[0].mode == "L"
    engine.assert_called_once()
    resized = engine.call_args.args[0]
    assert resized.mode == "L" and resized.size == (2000, 40)
    forbidden.assert_not_called()
