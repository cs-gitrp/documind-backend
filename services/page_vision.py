"""
U1, GPU part: read tables and charts from page images, after a PDF is indexed (docs/product/TRD.md §6 U1).

Text extraction keeps a table's words but not always its columns: a tick under "Medicare pays first" and one
under "Other insurance pays first" both come out as a bare "✓". A chart's line carries no text at all. So,
as a background job after indexing:

1. pick the pages likely to hold tables or charts (`select_pages`: PyMuPDF's table finder and vector-drawing
   density on born-digital pages, ruling lines on scanned ones), at most VISION_MAX_PAGES per document;
2. on the GPU, Granite Docling v2 converts each picked page image to DocLang (`convert_pages`), and Granite
   Vision 5.0 summarises each chart it found and reads its data (`describe_charts`);
3. each table becomes chunks whose rows name their columns ("Your situation: … · Medicare pays first: ✓"),
   each chart a chunk that says its description was generated from the image; both are added to the
   document's index next to the text chunks (`add_chunks`), with kind "table" / "figure" in the meta.

Docling's own picture descriptions are not used: on a page of three different line charts it gave all three
the same wrong description. Granite Vision only sees charts (Docling's picture class), cropped at 288 dpi.

Torch and transformers are imported only inside the GPU functions (requirements-gpu.txt on the Space); the
server process stays torch-free. With no GPU (local runs, budget spent) the job ends quietly and the
document keeps its text index. VISION_CPU=1 runs the same models on the CPU (minutes per page; development
and evals only).
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz
import numpy as np

from config import INDEX_DIR
from services import features, gpu

logger = logging.getLogger(__name__)

features.register("vision_pages", default=True)        # U1: tables and charts read from page images on the GPU

PAGE_MODEL = os.getenv("VISION_PAGE_MODEL", "ibm-granite/granite-docling-v2-500m")
CHART_MODEL = os.getenv("VISION_CHART_MODEL", "ibm-granite/granite-vision-5.0-4b")
MAX_PAGES = int(os.getenv("VISION_MAX_PAGES", "12"))
PAGE_DPI = 144                      # Docling's page scale (2x of 72 dpi)
CHART_DPI = 288                     # Granite Vision's card: chart values come out wrong at lower resolution
GRID = 512                          # DocLang locations are on a 512 x 512 grid
CHART_CLASSES = ("chart", "graph", "plot")
FIGURE_NOTE = "Described by an AI model from the chart image; values are approximate readings, not printed numbers."


# ── 1. Which pages ──

def _ruling_lines(page: fitz.Page) -> int:
    """Long straight dark runs on a 50 dpi render: table rules, chart axes and frames (scanned pages)."""
    pix = page.get_pixmap(dpi=50, colorspace=fitz.csGRAY)
    dark = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w) < 200
    count = 0
    for m, size in ((dark, pix.w), (dark.T, pix.h)):
        for row in m[m.sum(axis=1) >= size * 0.2]:
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            if (np.where(d == -1)[0] - np.where(d == 1)[0]).max(initial=0) >= size * 0.2:
                count += 1
    return count


def page_score(page: fitz.Page, kind: str) -> tuple[int, int]:
    """(tables, charts) signal for one page; (0, 0) means not worth a GPU pass."""
    if kind == "scanned":
        lines = _ruling_lines(page)
        return (lines, 0) if lines >= 6 else (0, 0)
    if kind != "text":
        return 0, 0
    tables = 0
    try:
        for t in page.find_tables().tables:
            if t.row_count >= 3 and t.col_count >= 2:
                tables += t.row_count * t.col_count
    except Exception:  # noqa: BLE001 — the table finder fails on some malformed pages
        pass
    words = len(page.get_text("words"))
    paths = len(page.get_drawings())
    charts = paths if paths >= 150 and words < 600 else 0
    return tables, charts


def select_pages(path: str, kinds: list[str], limit: int = MAX_PAGES, scan_limit: int = 300) -> list[int]:
    """1-based pages to read, tables first (most cells), then charts, at most `limit`, in page order."""
    doc = fitz.open(path)
    scored = []
    for i, page in enumerate(doc):
        if i >= scan_limit:
            break
        tables, charts = page_score(page, kinds[i] if i < len(kinds) else "text")
        if tables or charts:
            scored.append((tables > 0, tables, charts, -(i + 1)))       # equal scores: earlier page first
    scored.sort(reverse=True)
    return sorted(-p for *_, p in scored[:limit])


def render(path: str, pages: list[int], dpi: int = PAGE_DPI) -> list[bytes]:
    doc = fitz.open(path)
    return [doc[p - 1].get_pixmap(dpi=dpi).tobytes("png") for p in pages]


# ── 2. The models (GPU; CPU only when VISION_CPU=1) ──

def _device_and_dtype():
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def _convert(images: list[bytes]) -> list[str]:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device, dtype = _device_and_dtype()
    processor = AutoProcessor.from_pretrained(PAGE_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(PAGE_MODEL, dtype=dtype).to(device).eval()
    out = []
    for png in images:
        image = Image.open(io.BytesIO(png)).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "<doclang>"}]}]

        def prepare(fine: bool):
            return processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                processor_kwargs={"fine_route": fine},
            ).to(device, dtype=dtype)

        inputs = prepare(False)
        # The model's density router: 256 tokens per tile for dense pages instead of 64.
        if model.model.predict_fine_route(inputs["pixel_values"], inputs["pixel_attention_mask"])[0]:
            inputs = prepare(True)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
        new = ids[0, inputs["input_ids"].shape[1]:]
        out.append(processor.decode(new, skip_special_tokens=False).removesuffix(processor.tokenizer.eos_token))
    return out


def _describe(images: list[bytes]) -> list[dict]:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device, _ = _device_and_dtype()
    processor = AutoProcessor.from_pretrained(CHART_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(CHART_MODEL, dtype=torch.bfloat16).to(device).eval()
    out = []
    for png in images:
        image = Image.open(io.BytesIO(png)).convert("RGB")
        result = {}
        # Summary only. <chart2csv> was measured and dropped: on the Fed's line charts it returned smooth
        # month-by-month series (1.8, 1.7, 1.6, …) far more precise than the plot can show, i.e. invented.
        for tag in ("<chart2summary>",):
            conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": tag}]}]
            text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True, do_pad=True).to(device)
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False, use_cache=True)
            result[tag.strip("<>")] = processor.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        out.append(result)
    return out


def _cpu_allowed() -> bool:
    return os.getenv("VISION_CPU", "0") == "1"


# Declared at import (ZeroGPU registers GPU functions at startup). Durations cover a capped batch.
convert_pages = gpu.gpu_task(duration=int(os.getenv("VISION_PAGES_SECONDS", "60")), background=True)(_convert)
describe_charts = gpu.gpu_task(duration=int(os.getenv("VISION_CHARTS_SECONDS", "45")), background=True)(_describe)


# ── 3. DocLang -> tables and charts -> chunks ──

@dataclass
class Table:
    page: int
    title: str
    headers: list[str]
    rows: list[list[str]]               # data rows; a row of one string is a section row ("You're 65 or older …")


@dataclass
class Figure:
    page: int
    kind: str                           # Docling's picture class: line_chart, bar_chart, photograph, …
    caption: str
    texts: list[str] = field(default_factory=list)
    box: tuple[int, int, int, int] = (0, 0, GRID, GRID)

    @property
    def is_chart(self) -> bool:
        return any(c in self.kind for c in CHART_CLASSES)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def parse(doclang: str, page: int) -> tuple[list[Table], list[Figure]]:
    from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
    from docling_core.types.doc import PictureItem, SectionHeaderItem, TableItem, TextItem

    doc = DocLangDocDeserializer().deserialize_str(doclang)
    tables, figures = [], []
    last_heading = ""
    for item, _ in doc.iterate_items():
        if isinstance(item, SectionHeaderItem) or (isinstance(item, TextItem) and re.match(r"(Table|Figure|Chart|Exhibit)\s+[\dA-Z]", item.text or "")):
            last_heading = _clean(item.text)
        if isinstance(item, TableItem):
            grid = item.data.grid
            header_rows = 0
            while header_rows < len(grid) and grid[header_rows] and all(c.column_header for c in grid[header_rows]):
                header_rows += 1
            ncols = item.data.num_cols
            headers = []
            for j in range(ncols):
                parts = []
                for r in grid[:header_rows]:
                    t = _clean(r[j].text) if j < len(r) else ""
                    if t and (not parts or parts[-1] != t):
                        parts.append(t)
                headers.append(" / ".join(parts))
            rows = []
            for r in grid[header_rows:]:
                cells = [_clean(c.text) for c in r]
                if not any(cells):
                    continue
                distinct = {c for c in cells if c}
                if any(c.row_section for c in r) or (len(r) > 1 and len(distinct) == 1 and all(cells)):
                    rows.append([next(iter(distinct))])           # spans the table: a section row
                else:
                    rows.append(cells)
            title = _clean(item.caption_text(doc)) or last_heading
            if rows:
                tables.append(Table(page, title, headers, rows))
        elif isinstance(item, PictureItem):
            pred = (item.meta.classification.predictions if item.meta and item.meta.classification else [])
            kind = pred[0].class_name if pred else "picture"
            texts = [_clean(c.resolve(doc).text) for c in item.children if getattr(c.resolve(doc), "text", None)]
            box = item.prov[0].bbox if item.prov else None
            caption = _clean(item.caption_text(doc))
            if re.match(r"(Sources?|Notes?):", caption) and last_heading:   # Docling took the source line as the caption
                caption = f"{last_heading} ({caption})"
            figures.append(Figure(page, kind, caption or last_heading, [t for t in texts if t],
                                  (int(box.l), int(box.t), int(box.r), int(box.b)) if box else (0, 0, GRID, GRID)))
    return tables, figures


def table_chunks(t: Table, max_chars: int = 1024) -> list[str]:
    """Each row names its columns, so a chunk cut mid-table still says what every value is. A section row
    ("You're 65 or older …") is carried into the rows under it."""
    head = f"Table on page {t.page}" + (f": {t.title}" if t.title else "")
    lines, section = [], ""
    for r in t.rows:
        if len(r) == 1 and len(t.headers) > 1:
            section = r[0]
            continue
        cells = []
        for j, v in enumerate(r):
            name = t.headers[j] if j < len(t.headers) and t.headers[j] else f"Column {j + 1}"
            if j == 0 and section:
                v = f"{section} → {v}" if v else section
            cells.append(f"{name}: {v if v else '(empty)'}")
        lines.append("- " + " · ".join(cells))
    chunks, cur = [], [head]
    for line in lines:
        if len("\n".join(cur + [line])) > max_chars and len(cur) > 1:
            chunks.append("\n".join(cur))
            cur = [head + " (continued)"]
        cur.append(line)
    if len(cur) > 1:
        chunks.append("\n".join(cur))
    return chunks


def figure_chunks(f: Figure, chart: dict, max_chars: int = 1024) -> list[str]:
    """The model's chart summary, split at paragraphs; every chunk carries the figure's title and the note
    that an AI read it (values approximate). No summary: no chunks (the page text already has the labels)."""
    paras = [_clean(p) for p in re.split(r"\n\s*\n", chart.get("chart2summary", "") or "") if _clean(p)]
    if not paras:
        return []
    head = [f"Figure on page {f.page}" + (f": {f.caption}" if f.caption else ""), f"({FIGURE_NOTE})"]
    chunks, cur = [], []
    for para in paras:
        if cur and len("\n".join(head + cur + [para])) > max_chars:
            chunks.append("\n".join(head + cur))
            cur = []
        cur.append(para)
    chunks.append("\n".join(head + cur))
    return chunks


def crops(path: str, figures: list[Figure]) -> list[bytes]:
    doc = fitz.open(path)
    out = []
    for f in figures:
        page = doc[f.page - 1]
        W, H = page.rect.width, page.rect.height
        x0, y0, x1, y1 = f.box
        clip = fitz.Rect(x0 / GRID * W, y0 / GRID * H, x1 / GRID * W, y1 / GRID * H)
        out.append(page.get_pixmap(dpi=CHART_DPI, clip=clip).tobytes("png"))
    return out


# ── 4. Into the index ──

def add_chunks(doc_id: str, items: list[dict], index_dir: str | Path = INDEX_DIR) -> int:
    """Append chunks ({text, page, kind}) to a document's index; returns the new total. Earlier vision chunks
    are replaced, so a rerun doesn't duplicate them. Text chunks keep their ids (saved citations stay valid)."""
    import faiss

    from services.embeddings import get_model

    meta_path = Path(index_dir) / f"{doc_id}_meta.json"
    index_path = Path(index_dir) / f"{doc_id}.index"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n = len(meta["chunks"])
    kinds = meta.get("kinds") or ["text"] * n
    keep = [i for i in range(n) if kinds[i] == "text"]
    index = faiss.read_index(str(index_path))
    vectors = index.reconstruct_n(0, index.ntotal)[keep] if keep else np.zeros((0, index.d), dtype=np.float32)
    chunks = [meta["chunks"][i] for i in keep]
    pages = [(meta.get("pages") or [1] * n)[i] for i in keep]
    spans = [meta["spans"][i] for i in keep] if meta.get("spans") else None
    new_vecs = get_model().encode([it["text"] for it in items]).astype(np.float32) if items else np.zeros((0, index.d), np.float32)
    fresh = faiss.IndexFlatL2(index.d)
    fresh.add(np.vstack([vectors, new_vecs]).astype(np.float32))
    meta.update({
        "chunks": chunks + [it["text"] for it in items],
        "pages": pages + [it["page"] for it in items],
        "kinds": ["text"] * len(chunks) + [it["kind"] for it in items],
    })
    if spans is not None:
        meta["spans"] = spans + [None] * len(items)
    tmp_index, tmp_meta = index_path.with_suffix(".index.tmp"), meta_path.with_suffix(".json.tmp")
    faiss.write_index(fresh, str(tmp_index))
    tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp_index, index_path)                 # index first: a reader between the two sees extra vectors,
    os.replace(tmp_meta, meta_path)                   # which retrieval skips (ids past the chunk list)
    return len(meta["chunks"])


def chunks_from(path: str, doclangs: dict[int, str], charts: dict[tuple[int, int], dict]) -> tuple[list[dict], dict]:
    """Chunks for the index from page DocLang and chart outputs; `charts` maps (page, figure no.) -> output."""
    items, stats = [], {"tables": 0, "charts": 0}
    for page, dl in sorted(doclangs.items()):
        try:
            tables, figures = parse(dl, page)
        except Exception as e:  # noqa: BLE001 — a malformed page output loses that page, not the document
            logger.warning("vision: could not parse page %s of %s: %s", page, path, e)
            continue
        for t in tables:
            for c in table_chunks(t):
                items.append({"text": c, "page": page, "kind": "table"})
            stats["tables"] += 1
        for k, f in enumerate([f for f in figures if f.is_chart], 1):
            parts = figure_chunks(f, charts.get((page, k), {}))
            items += [{"text": c, "page": page, "kind": "figure"} for c in parts]
            stats["charts"] += bool(parts)
    return items, stats


def enrich(doc_id: str, path: str, kinds: list[str]) -> dict:
    """The background job: pick pages, read them on the GPU, add table and chart chunks. Never raises for
    'no GPU today'; returns what it did for the document's ingest report."""
    if not features.enabled("vision_pages"):
        return {"status": "off"}
    if not (gpu.available() or _cpu_allowed()):
        return {"status": "no_gpu"}                      # before picking pages: that costs ~0.25 s a page
    pages = select_pages(path, kinds)
    if not pages:
        return {"status": "nothing_to_read"}
    fallback_pages = _convert if _cpu_allowed() else None
    try:
        doclangs = dict(zip(pages, convert_pages(render(path, pages), fallback=fallback_pages)))
    except gpu.GpuUnavailable:
        return {"status": "no_gpu", "pages": pages}
    figures = []
    for page, dl in doclangs.items():
        try:
            figures += [(page, k, f) for k, f in enumerate([f for f in parse(dl, page)[1] if f.is_chart], 1)]
        except Exception:  # noqa: BLE001
            continue
    charts: dict[tuple[int, int], dict] = {}
    if figures:
        try:
            outs = describe_charts(crops(path, [f for *_, f in figures]), fallback=_describe if _cpu_allowed() else None)
            charts = {(p, k): o for (p, k, _), o in zip(figures, outs)}
        except gpu.GpuUnavailable:
            pass                                         # tables still go in; charts wait for another day
    items, stats = chunks_from(path, doclangs, charts)
    total = add_chunks(doc_id, items)
    return {"status": "done", "pages": pages, **stats, "chunks": len(items), "total_chunks": total,
            "charts_pending": bool(figures) and not charts}
