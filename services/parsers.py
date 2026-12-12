"""
Read an uploaded file into pages of text. Deliberately light (PyMuPDF and python-docx only): it runs in a
separate, limited process for every upload (services/safe_parse.py), so it must start fast and must not pull
in the search stack, whose libraries reserve gigabytes of address space up front.
"""

from __future__ import annotations

from services.safe_parse import check_pages, check_text


def load_document(file_path: str, file_type: str):
    """Pages of text from an uploaded file. Never call it on an untrusted file in the API process: use
    services.ingestion.read_document, which runs it under limits."""
    if file_type == "pdf":
        import fitz  # PyMuPDF

        doc = fitz.open(file_path)
        check_pages(len(doc))
        page_texts = [{"page": i + 1, "text": page.get_text()} for i, page in enumerate(doc)]
        check_text(page_texts)
        return page_texts, len(doc)
    if file_type == "docx":
        from docx import Document as DocxDocument

        text = "\n".join(p.text for p in DocxDocument(file_path).paragraphs)
        check_text([{"text": text}])
        return [{"page": 1, "text": text}], 1
    if file_type == "txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        check_text([{"text": text}])
        # A form feed separates pages (D4 imports: a page's sections, a video's minutes); plain .txt has none.
        parts = text.split("\f") if "\f" in text else [text]
        return [{"page": i + 1, "text": t} for i, t in enumerate(parts)], len(parts)
    raise ValueError(f"Unsupported file type: {file_type}")
