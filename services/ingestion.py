import json
import os

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import INDEX_DIR
from services.embeddings import get_model
from services.parsers import load_document  # noqa: F401  (re-exported: callers import it from here)


def read_document(file_path: str, file_type: str):
    """load_document in a child process with time, memory, page and text limits (services/safe_parse.py)."""
    from services import safe_parse

    return safe_parse.run("services.parsers.load_document", file_path, file_type)


def chunk_and_embed(page_texts: list, chunk_size: int, chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    chunks = []
    chunk_pages = []
    
    for page_data in page_texts:
        page_chunks = splitter.split_text(page_data["text"])
        for chunk in page_chunks:
            chunks.append(chunk)
            chunk_pages.append(page_data["page"])
    
    # English documents: MiniLM, as benchmarked. Another language: the multilingual model (services/multilingual.py).
    from services import multilingual

    embedder, language = multilingual.embedder_for_text(" ".join(chunks))
    embeddings = multilingual.passage_vectors(chunks, embedder) if chunks else get_model().encode([], show_progress_bar=False)
    return chunks, chunk_pages, embeddings, {"embedder": embedder, "language": language}

def save_faiss_index(doc_id: str, chunks: list, chunk_pages: list, embeddings, spans: list | None = None,
                     info: dict | None = None):
    os.makedirs(INDEX_DIR, exist_ok=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype(np.float32))

    index_path = os.path.join(INDEX_DIR, f"{doc_id}.index")
    meta_path = os.path.join(INDEX_DIR, f"{doc_id}_meta.json")

    faiss.write_index(index, index_path)
    with open(meta_path, "w") as f:
        # spans: each chunk's [start, end] in its page text (S2 source viewer); None where not found.
        # info: {"embedder", "language"}, written only for a multilingual index (no key = MiniLM, as before)
        extra = info if info and info.get("embedder") != "minilm" else {}
        json.dump({"chunks": chunks, "pages": chunk_pages, **({"spans": spans} if spans is not None else {}), **extra}, f)

    return index_path

class NoTextError(ValueError):
    """The document has no text we could read (shown to the user as the reason indexing failed)."""


def run_ingestion(file_path: str, file_type: str, doc_id: str,
                  chunk_size: int = 1024, chunk_overlap: int = 128, progress=None):
    """
    Read, chunk, embed and index a document. PDF pages without a usable text layer are OCRed (U1,
    services/pages.py), which also writes an invisible text layer into the stored PDF; `progress(message)`
    is called while that runs.
    """
    report = None
    if file_type == "pdf":
        from services.pages import read_pdf_isolated

        page_texts, report = read_pdf_isolated(file_path, progress)     # untrusted: OCR in a limited child process
        page_count = len(page_texts)
    else:
        page_texts, page_count = read_document(file_path, file_type)     # untrusted: parsed in a limited child process
    if not any(p["text"].strip() for p in page_texts):
        raise NoTextError("No readable text was found in this document.")
    if progress:
        progress("Indexing")
    chunks, chunk_pages, embeddings, info = chunk_and_embed(page_texts, chunk_size, chunk_overlap)
    from services.sources import compute_spans

    # Spans point into the text the source viewer reads back from the file. For OCRed pages that is the
    # invisible layer (same words, line breaks where the paragraphs were joined), so match against it.
    layer = read_document(file_path, file_type)[0] if report and report["ocr_pages"] else page_texts
    index_path = save_faiss_index(doc_id, chunks, chunk_pages, embeddings, compute_spans(layer, chunks, chunk_pages), info)
    full_text = " ".join([p["text"] for p in page_texts])
    summary = full_text[:200].replace("\n", " ").strip()
    return {
        "page_count": page_count,
        "chunk_count": len(chunks),
        "index_path": index_path,
        "summary": summary,
        "report": report,
        "language": info["language"],
    }


def index_text_only(doc_id: str, page_texts: list[dict], chunk_size: int, chunk_overlap: int, kind: str = "text") -> dict:
    """Index text that isn't in the file itself (a picture's AI description when it has no readable words):
    no spans, since the viewer can't find these words on the page. Same result shape as run_ingestion."""
    chunks, chunk_pages, embeddings, info = chunk_and_embed(page_texts, chunk_size, chunk_overlap)
    if not chunks:
        raise NoTextError("No readable text was found in this document.")
    index_path = save_faiss_index(doc_id, chunks, chunk_pages, embeddings, info=info)
    if kind != "text":                                    # e.g. "figure": answers say it was written by an AI model
        meta_path = os.path.join(INDEX_DIR, f"{doc_id}_meta.json")
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        meta["kinds"] = [kind] * len(chunks)
        with open(meta_path, "w") as f:
            json.dump(meta, f)
    text = " ".join(p["text"] for p in page_texts)
    return {"page_count": max((p["page"] for p in page_texts), default=1), "chunk_count": len(chunks),
            "index_path": index_path, "summary": text[:200].replace("\n", " ").strip(), "language": info["language"]}
