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
    
    embeddings = get_model().encode(chunks, show_progress_bar=False)
    return chunks, chunk_pages, embeddings

def save_faiss_index(doc_id: str, chunks: list, chunk_pages: list, embeddings, spans: list | None = None):
    os.makedirs(INDEX_DIR, exist_ok=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype(np.float32))

    index_path = os.path.join(INDEX_DIR, f"{doc_id}.index")
    meta_path = os.path.join(INDEX_DIR, f"{doc_id}_meta.json")

    faiss.write_index(index, index_path)
    with open(meta_path, "w") as f:
        # spans: each chunk's [start, end] in its page text (S2 source viewer); None where not found.
        json.dump({"chunks": chunks, "pages": chunk_pages, **({"spans": spans} if spans is not None else {})}, f)

    return index_path

def run_ingestion(file_path: str, file_type: str, doc_id: str,
                  chunk_size: int = 1024, chunk_overlap: int = 128):
    page_texts, page_count = read_document(file_path, file_type)     # untrusted: parsed in a limited child process
    chunks, chunk_pages, embeddings = chunk_and_embed(page_texts, chunk_size, chunk_overlap)
    from services.sources import compute_spans

    index_path = save_faiss_index(doc_id, chunks, chunk_pages, embeddings, compute_spans(page_texts, chunks, chunk_pages))
    full_text = " ".join([p["text"] for p in page_texts])
    summary = full_text[:200].replace("\n", " ").strip()
    return {
        "page_count": page_count,
        "chunk_count": len(chunks),
        "index_path": index_path,
        "summary": summary
    }