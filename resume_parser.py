"""
resume_parser.py
Extracts raw text from an uploaded resume (PDF or DOCX) and does light
cleaning so it can be fed into both the ML classifier and the rule-based
ATS analyzer.
"""

import re
import io
import pdfplumber
import docx


def extract_text_from_pdf(file_bytes: bytes) -> str:
    text_chunks = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_chunks.append(page_text)
    return "\n".join(text_chunks)


def extract_text_from_docx(file_bytes: bytes) -> str:
    document = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs)


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Dispatch based on file extension."""
    filename = filename.lower()
    if filename.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif filename.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    else:
        raise ValueError("Unsupported file type. Please upload a PDF or DOCX resume.")


def clean_text(raw_text: str) -> str:
    """Basic cleaning used before feeding text into the ML model."""
    text = raw_text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # URLs
    text = re.sub(r"\S+@\S+", " ", text)                  # emails
    text = re.sub(r"[^a-z0-9\s\.\%\-\+]", " ", text)      # keep useful punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_bullets(raw_text: str):
    """Roughly splits the resume into bullet-like lines for style analysis."""
    lines = [l.strip() for l in raw_text.split("\n") if l.strip()]
    bullets = [
        l for l in lines
        if len(l) > 25 and not l.isupper() and not re.match(r"^[A-Z\s&/,-]{5,}$", l)
    ]
    return bullets


def get_word_count(raw_text: str) -> int:
    return len(raw_text.split())
