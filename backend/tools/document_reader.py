"""
backend/tools/document_reader.py

Reads PDF, TXT, and Markdown files and returns extracted plain text.

Libraries used:
- pypdf  (PDF)
- python-docx  (DOCX — bonus support)
- built-in open()  (TXT, MD)
"""

import os
import logging

logger = logging.getLogger("rovix.document_reader")


def load_document(file_path: str) -> str:
    """
    Load a document from disk and return its full text content.

    Supported formats:
    - .pdf   (via pypdf)
    - .docx  (via python-docx)
    - .txt   (built-in)
    - .md    (built-in)

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file type is unsupported.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Document not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    logger.info(f"[DOC_READER] loading {ext} file: {file_path}")

    if ext == ".pdf":
        return _read_pdf(file_path)
    elif ext == ".docx":
        return _read_docx(file_path)
    elif ext in (".txt", ".md", ".markdown"):
        return _read_text(file_path)
    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            "Supported formats: .pdf, .docx, .txt, .md"
        )


# ------------------------------------------------------------------ #
#  Internal readers
# ------------------------------------------------------------------ #

def _read_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {i + 1}]\n{text.strip()}")
    full_text = "\n\n".join(pages)
    logger.info(f"[DOC_READER] PDF: {len(reader.pages)} pages, {len(full_text)} chars")
    return full_text


def _read_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    full_text = "\n\n".join(paragraphs)
    logger.info(f"[DOC_READER] DOCX: {len(paragraphs)} paragraphs, {len(full_text)} chars")
    return full_text


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    logger.info(f"[DOC_READER] TXT/MD: {len(text)} chars")
    return text
