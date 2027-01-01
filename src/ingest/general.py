"""Catalogue-independent PDF/TXT ingestion for the general document library.

This module only processes supplied bytes; it does not access storage or services.
"""
from dataclasses import dataclass
import hashlib
import io
import os
import re
import shutil
import unicodedata

import pymupdf

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 20
MAX_PIXELS = 12_000_000


class IngestionError(ValueError):
    """An input cannot be safely or completely processed."""


@dataclass(frozen=True)
class Page:
    number: int | None
    text: str
    source: str


def _ocr_page(page, language: str) -> str:
    import pytesseract
    from PIL import Image

    tesseract = (os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
                 or (r"C:\Program Files\Tesseract-OCR\tesseract.exe"
                     if os.path.isfile(r"C:\Program Files\Tesseract-OCR\tesseract.exe") else None))
    if not tesseract:
        raise IngestionError("Tesseract is unavailable; install it and add it to PATH.")
    pytesseract.pytesseract.tesseract_cmd = tesseract
    rect = page.rect
    scale = min(200 / 72, (MAX_PIXELS / max(rect.width * rect.height, 1)) ** 0.5)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    with Image.open(io.BytesIO(pix.tobytes("png"))) as image:
        try:
            return pytesseract.image_to_string(image, lang=language, timeout=90).strip()
        except (RuntimeError, pytesseract.TesseractError) as exc:
            raise IngestionError("OCR failed or timed out. Try a clearer or shorter PDF.") from exc


def extract_document(filename: str, data: bytes, *, ocr_language: str = "eng", ocr=None) -> list[Page]:
    """Extract TXT or PDF, preserving PDF page numbers and OCR provenance.

    Sparse PDF pages use OCR when they contain images. Text-only short pages are
    preserved, rather than discarded or unnecessarily sent to OCR.
    """
    if not data or len(data) > MAX_BYTES:
        raise IngestionError("File must be nonempty and at most 10 MB.")
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension == "txt":
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise IngestionError("Text files must use UTF-8 encoding.") from exc
        if not text.strip() or "\x00" in text:
            raise IngestionError("Text file is empty or contains binary data.")
        return [Page(None, text, "text")]
    if extension != "pdf" or not data.startswith(b"%PDF-"):
        raise IngestionError("Only PDF and UTF-8 TXT files are supported.")
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise IngestionError("PDF could not be opened.") from exc
    pages = []
    with pdf:
        if pdf.needs_pass:
            raise IngestionError("Password-protected PDFs are not supported.")
        if not 0 < len(pdf) <= MAX_PAGES:
            raise IngestionError(f"PDF must contain between 1 and {MAX_PAGES} pages.")
        for number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            source = "pdf_text"
            if len(text) < 50 and page.get_images():
                result = (ocr or _ocr_page)(page, ocr_language).strip()
                if result:
                    text, source = result, "ocr"
                elif not text:
                    raise IngestionError(f"OCR extracted no text from page {number}.")
            pages.append(Page(number, text, source))
    if not any(page.text.strip() for page in pages):
        raise IngestionError("Document contains no extractable text.")
    return pages


def make_chunks(document_id: str, filename: str, pages: list[Page], *, size: int = 300, overlap: int = 40) -> list[dict]:
    """Split each page into overlapping word chunks with deterministic identifiers."""
    if not document_id or size < 1 or not 0 <= overlap < size:
        raise ValueError("document_id and valid chunk size/overlap are required")
    chunks = []
    for page in pages:
        text = unicodedata.normalize("NFC", page.text)
        words = re.findall(r"\S+", text)
        for start in range(0, len(words), size - overlap):
            part = words[start:start + size]
            if not part:
                break
            chunk_text = " ".join(part)
            digest = hashlib.sha256(f"{document_id}\0{page.number}\0{start}\0{chunk_text}".encode()).hexdigest()
            chunks.append({"chunk_id": digest, "document_id": document_id, "filename": filename,
                           "page": page.number, "source": page.source, "word_offset": start, "text": chunk_text})
            if start + size >= len(words):
                break
    return chunks
