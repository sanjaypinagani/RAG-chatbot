"""Isolated Streamlit PDF/OCR feasibility test. No remote storage or APIs."""
import io
import os
import shutil
import time

import fitz
import psutil
import pytesseract
import streamlit as st
from PIL import Image

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 20
MAX_PIXELS = 12_000_000

st.set_page_config(page_title="PDF OCR test", layout="wide")
st.title("PDF upload and OCR test")
st.caption("English OCR · up to 10 MB and 20 pages · files are processed in memory")
st.info("Use sample documents only. This test does not save uploads or extracted text.")
upload = st.file_uploader("Choose a PDF", type=["pdf"])
mode = st.radio("Text extraction", ["Automatic: OCR pages with little text", "OCR every page"], horizontal=True)

if upload and st.button("Process PDF", type="primary"):
    if upload.size > MAX_BYTES:
        st.error("The file exceeds the 10 MB test limit.")
        st.stop()
    tesseract = (os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
                 or (r"C:\Program Files\Tesseract-OCR\tesseract.exe"
                     if os.path.isfile(r"C:\Program Files\Tesseract-OCR\tesseract.exe") else None))
    if not tesseract:
        st.error("Tesseract is not installed or is not on PATH.")
        st.stop()
    pytesseract.pytesseract.tesseract_cmd = tesseract
    try:
        pdf = fitz.open(stream=upload.getvalue(), filetype="pdf")
        if pdf.needs_pass:
            st.error("Password-protected PDFs are not supported in this test.")
            pdf.close()
            st.stop()
        if len(pdf) > MAX_PAGES:
            st.error("This test accepts at most 20 pages.")
            pdf.close()
            st.stop()
        started = time.perf_counter()
        process = psutil.Process()
        peak_rss = process.memory_info().rss
        pages = []
        progress = st.progress(0)
        with pdf:
            for index, page in enumerate(pdf):
                page_started = time.perf_counter()
                extracted = page.get_text("text").strip()
                use_ocr = mode == "OCR every page" or len(extracted) < 50
                if use_ocr:
                    rect = page.rect
                    scale = min(200 / 72, (MAX_PIXELS / max(rect.width * rect.height, 1)) ** 0.5)
                    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                    image = Image.open(io.BytesIO(pix.tobytes("png")))
                    extracted = pytesseract.image_to_string(image, lang="eng", timeout=90).strip()
                    image.close()
                    del pix
                peak_rss = max(peak_rss, process.memory_info().rss)
                pages.append((index + 1, "OCR" if use_ocr else "PDF text", time.perf_counter() - page_started, extracted))
                progress.progress((index + 1) / len(pdf))
        st.success(f"Processed {len(pages)} pages in {time.perf_counter() - started:.1f} seconds.")
        st.caption(f"Observed Python process memory: {peak_rss / 1024**2:.0f} MB. This excludes Tesseract subprocess memory and is not a true peak.")
        for number, method, seconds, content in pages:
            with st.expander(f"Page {number} · {method} · {seconds:.1f}s"):
                st.text(content or "No text extracted.")
    except Exception as exc:
        st.error(f"Processing failed: {type(exc).__name__}: {exc}")
