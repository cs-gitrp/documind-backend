"""
U1 Scanned PDFs (PRD U1, TRD §6 U1): every PDF page is classified at ingestion, and pages without a usable
text layer are read by OCR.

Classes:
  text     a usable text layer: extracted as before
  scanned  no text (or a garbled one) and the page is mostly image, or text drawn as vector paths:
           rendered at 200 dpi and read by RapidOCR (ONNX, CPU)
  empty    no text and nothing to read (blank pages, separators)

OCR output is written back into the stored PDF as an invisible text layer (render mode 3, like ocrmypdf), each
line placed and stretched over the words it came from. So the rest of the app treats the page as born
digital: the source viewer's pdf.js text layer highlights passages on scans, page text and spans come from the
same layer, and a downloaded file is searchable.

Reading order: lines are grouped into columns when the page has a clear gutter (full-width lines such as
titles split the page into bands), then into paragraphs by vertical gaps, so the chunker splits at paragraph
boundaries.

The GPU path (VLM page parsing for tables and figures) builds on this; without it, figures and charts on
scanned pages are not described (the web app says so).
"""

from __future__ import annotations

import logging
import os
import statistics
import threading
from dataclasses import dataclass, field

import fitz  # PyMuPDF
import numpy as np

logger = logging.getLogger(__name__)

DPI = 200
MIN_TEXT_CHARS = 40            # fewer non-space characters than this = no usable text layer
MIN_IMAGE_COVER = 0.3          # share of the page covered by images for an image page
VECTOR_TEXT_DRAWINGS = 400     # this many vector paths and no text: probably outlined text, worth reading
MIN_LINE_SCORE = 0.5
OCR_MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "200"))
# A page image is width x height pixels at the render dpi. A hostile or odd PDF can declare a page metres wide, and
# rendering it at 200 dpi would need gigabytes; above this the page renders at a lower dpi, or not at all.
MAX_RENDER_PIXELS = int(os.getenv("MAX_RENDER_PIXELS", str(40_000_000)))   # an A4 page at 200 dpi is ~3.9 M
MIN_RENDER_DPI = 72


class PageTooLarge(ValueError):
    """The page can't be rendered within MAX_RENDER_PIXELS even at MIN_RENDER_DPI."""


def render_dpi(page: fitz.Page, dpi: int, max_pixels: int | None = None, clip: fitz.Rect | None = None,
               min_dpi: int | None = None) -> int:
    """`dpi`, lowered so the page (or `clip` on it) renders within `max_pixels` (MAX_RENDER_PIXELS); raises
    PageTooLarge when even `min_dpi` (MIN_RENDER_DPI, or `dpi` if lower) would be over it."""
    max_pixels = max_pixels or MAX_RENDER_PIXELS
    rect = clip or page.rect
    area = (rect.width / 72) * (rect.height / 72)                      # square inches
    fit = int((max_pixels / area) ** 0.5) if area > 0 else dpi
    if min(dpi, fit) < min(dpi, min_dpi or MIN_RENDER_DPI):
        raise PageTooLarge(f"page {page.number + 1} is too large to render ({page.rect.width:.0f} x {page.rect.height:.0f} pt)")
    return min(dpi, fit)


@dataclass
class Line:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    score: float

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class PageInfo:
    kind: str                       # text | scanned | empty
    text_chars: int
    image_cover: float
    garbled: bool = False
    lines: list[Line] = field(default_factory=list)


# ── Classification ───────────────────────────────────────────────────────

def _image_cover(page: fitz.Page) -> float:
    """Share of the page covered by images (union approximated on a coarse grid)."""
    area = page.rect
    if area.is_empty:
        return 0.0
    grid = np.zeros((50, 50), dtype=bool)
    for info in page.get_image_info():
        r = fitz.Rect(info["bbox"]) & area
        if r.is_empty:
            continue
        x0, x1 = int(50 * (r.x0 - area.x0) / area.width), int(np.ceil(50 * (r.x1 - area.x0) / area.width))
        y0, y1 = int(50 * (r.y0 - area.y0) / area.height), int(np.ceil(50 * (r.y1 - area.y0) / area.height))
        grid[y0:y1, x0:x1] = True
    return float(grid.mean())


def is_garbled(text: str) -> bool:
    """A text layer that is there but unreadable: replacement characters, or mostly symbols (bad embedded
    OCR, fonts without a Unicode map)."""
    chars = [c for c in text if not c.isspace()]
    if len(chars) < MIN_TEXT_CHARS:
        return False
    bad = sum(c == "�" or (not c.isalnum() and c not in ".,;:!?'\"()-–—%$€£/&@#*+=[]") for c in chars)
    letters = sum(c.isalpha() for c in chars)
    return bad / len(chars) > 0.3 or letters / len(chars) < 0.3


def classify(page: fitz.Page) -> PageInfo:
    text = page.get_text()
    chars = sum(not c.isspace() for c in text)
    cover = _image_cover(page)
    garbled = is_garbled(text)
    if chars >= MIN_TEXT_CHARS and not (garbled and cover >= MIN_IMAGE_COVER):
        return PageInfo("text", chars, cover)
    if cover >= MIN_IMAGE_COVER or garbled:
        return PageInfo("scanned", chars, cover, garbled)
    if chars < MIN_TEXT_CHARS and len(page.get_drawings()) >= VECTOR_TEXT_DRAWINGS:
        return PageInfo("scanned", chars, cover)
    return PageInfo("text" if chars else "empty", chars, cover)


# ── OCR ──────────────────────────────────────────────────────────────────

_engine = None
_init_lock = threading.Lock()      # creating the engine
_run_lock = threading.Lock()       # one page at a time: the engine already uses every allowed core


def _ocr_engine():
    global _engine
    with _init_lock:
        if _engine is None:
            from rapidocr import RapidOCR

            from services.cpu import cpu_budget

            # No per-line angle classifier: it flips single upside-down lines, which hides an upside-down page
            # (its lines read with high confidence in reverse order). Whole-page orientation is handled below.
            _engine = RapidOCR(params={"Global.log_level": "warning", "Global.use_cls": False,
                                       "EngineConfig.onnxruntime.intra_op_num_threads": cpu_budget()})
        return _engine


def _render(page: fitz.Page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=render_dpi(page, dpi), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    return np.repeat(img, 3, axis=2) if pix.n == 1 else img


def _run(img: np.ndarray):
    engine = _ocr_engine()
    with _run_lock:
        return engine(np.ascontiguousarray(img))


def _quality(result) -> tuple[float, float, int]:
    """(share of wide boxes, mean score, characters x score) for one OCR result."""
    if result.boxes is None or not result.txts:
        return 0.0, 0.0, 0
    wide = sum((b[:, 0].max() - b[:, 0].min()) >= (b[:, 1].max() - b[:, 1].min()) for b in result.boxes)
    scores = [float(x) for x in result.scores]
    return wide / len(result.boxes), float(np.mean(scores)), int(sum(len(t) * s for t, s in zip(result.txts, scores, strict=False)))


def upright(page: fitz.Page) -> int:
    """
    Quarter turns (clockwise, as /Rotate counts them) that make the page's text upright, from a cheap 100 dpi
    probe. Without the angle classifier, upside-down text reads at ~0.6 mean confidence (upright ~0.99) and
    sideways text gives tall boxes, so the orientation with wide boxes and the most confident text wins.
    """
    img = _render(page, 100)                                         # capped like every render (render_dpi)
    best_k, best = 0, None
    for k in range(4):
        wide, _, mass = _quality(_run(np.rot90(img, k)))
        key = (wide >= 0.5, mass)
        if best is None or key > best:
            best_k, best = k, key
    return (-best_k) % 4          # np.rot90 turns counter-clockwise; /Rotate turns clockwise


def ocr_lines(page: fitz.Page, dpi: int = DPI) -> list[Line]:
    """
    OCR one page. Boxes come back in page coordinates (points, as displayed: rotation applied). A page scanned
    sideways or upside down is turned upright first (its /Rotate is changed, so the viewer shows it upright too).
    """
    dpi = render_dpi(page, dpi)              # the dpi actually rendered: the boxes are scaled back by it below
    result = _run(_render(page, dpi))
    wide, mean, mass = _quality(result)
    if result.boxes is not None and len(result.boxes) and (wide < 0.5 or mean < 0.8):
        turns = upright(page)
        if turns:
            page.set_rotation((page.rotation + 90 * turns) % 360)
            retry = _run(_render(page, dpi))
            w2, _, m2 = _quality(retry)
            # Wide boxes first: sideways text can read confidently (tall crops are turned by the recogniser)
            # while its boxes, and so the reading order and the text layer, are still sideways.
            if (w2 >= 0.5, m2) > (wide >= 0.5, mass):
                result = retry
            else:                                 # the probe was wrong: keep the page as it was
                page.set_rotation((page.rotation - 90 * turns) % 360)
    if result.boxes is None or result.txts is None:
        return []
    scale = 72 / dpi
    out = []
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=False):
        text = " ".join(str(text).split())
        if not text or float(score) < MIN_LINE_SCORE:
            continue
        xs, ys = [float(p[0]) for p in box], [float(p[1]) for p in box]
        out.append(Line(text, min(xs) * scale, min(ys) * scale, max(xs) * scale, max(ys) * scale, float(score)))
    return out


# ── Reading order ────────────────────────────────────────────────────────

TOL = 6.0                       # points a cell may overhang the column split (table cells sit edge to edge)
_END = (".", ":", ";", "!", "?")


def _side_by_side(left: list[Line], right: list[Line]) -> int:
    """Left lines that share a visual row with some right line: the mark of real columns."""
    n = 0
    for a in left:
        if any(min(a.y1, b.y1) - max(a.y0, b.y0) > 0.5 * min(a.h, b.h) for b in right):
            n += 1
    return n


def _wrapped(lines: list[Line]) -> int:
    """Consecutive lines where a sentence runs on (no end punctuation, next starts lower case or continues)."""
    ordered = sorted(lines, key=lambda x: x.y0)
    return sum(1 for a, b in zip(ordered, ordered[1:], strict=False)
               if not a.text.rstrip().endswith(_END) and b.text[:1].islower())


def _gutter(lines: list[Line], width: float) -> float | None:
    """
    x where the page splits into two columns, or None for a single-column page.

    Candidates: the middle of an empty vertical strip (newspaper-style columns), and x positions where many
    lines start (left-aligned columns, including table cells that sit edge to edge with no gap at all). A
    candidate is accepted only if at least 3 lines on its left share a visual row with lines on its right
    (never true for single-column text, whatever its indentation) and one side has running, wrapped text (so
    a form's "Name: John Smith" rows are not split into a column of labels and a column of values).
    """
    narrow = [ln for ln in lines if ln.x1 - ln.x0 < 0.6 * width]
    if len(narrow) < 6:
        return None
    candidates: set[float] = set()
    bins = 200
    cover = np.zeros(bins, dtype=int)
    for ln in narrow:
        cover[max(0, int(bins * ln.x0 / width)):min(bins, int(np.ceil(bins * ln.x1 / width)))] += 1
    i = int(0.2 * bins)
    while i < int(0.8 * bins):
        if cover[i] == 0:
            j = i
            while j < int(0.8 * bins) and cover[j] == 0:
                j += 1
            if j - i >= 0.015 * bins:
                candidates.add((i + j) / 2 * width / bins)
            i = j
        else:
            i += 1
    starts: dict[int, list[float]] = {}
    for ln in narrow:
        if 0.2 * width <= ln.x0 <= 0.8 * width:
            starts.setdefault(int(ln.x0 // 4), []).append(ln.x0)
    for key in list(starts):
        near = starts[key] + starts.get(key - 1, []) + starts.get(key + 1, [])
        if len(near) >= 3:
            candidates.add(min(near) - 1)
    best, best_score = None, 0
    for c in candidates:
        left = [ln for ln in narrow if ln.x1 <= c + TOL and ln.x0 < c - TOL]
        right = [ln for ln in narrow if ln.x0 >= c - TOL]
        if len(left) < 3 or len(right) < 3:
            continue
        pairs = _side_by_side(left, right)
        if pairs < 3 or max(_wrapped(left), _wrapped(right)) < 2:
            continue
        if pairs > best_score:
            best, best_score = c, pairs
    return best


def _rows(lines: list[Line]) -> list[list[Line]]:
    """Group boxes on the same visual line (OCR sometimes splits one line into pieces), left to right."""
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda x: (x.cy, x.x0)):
        if rows and abs(ln.cy - statistics.mean(x.cy for x in rows[-1])) < 0.5 * max(ln.h, rows[-1][0].h):
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return [sorted(r, key=lambda x: x.x0) for r in rows]


def reading_order(lines: list[Line], width: float) -> list[list[Line]]:
    """Rows in reading order: column by column within bands split by full-width lines."""
    gx = _gutter(lines, width)
    if gx is None:
        return _rows(lines)
    out: list[list[Line]] = []
    band: list[Line] = []

    def flush():
        left = [ln for ln in band if ln.x0 < gx - TOL]
        right = [ln for ln in band if ln.x0 >= gx - TOL]
        out.extend(_rows(left))
        out.extend(_rows(right))
        band.clear()

    for ln in sorted(lines, key=lambda x: x.cy):
        if ln.x0 < gx - TOL and ln.x1 > gx + TOL:  # crosses the split: a title or full-width paragraph
            flush()
            out.append([ln])
        else:
            band.append(ln)
    flush()
    return out


def paragraphs(rows: list[list[Line]]) -> str:
    """Rows joined into text, with a blank line where the vertical gap is larger than usual (or a column ends)."""
    if not rows:
        return ""
    heights = [max(x.h for x in r) for r in rows]
    typical = statistics.median(heights)
    parts = [" ".join(x.text for x in rows[0])]
    for prev, row in zip(rows, rows[1:], strict=False):
        gap = min(x.y0 for x in row) - max(x.y1 for x in prev)
        new_para = gap > 0.9 * typical or gap < -2 * typical       # big gap, or back up the page (next column)
        parts.append(("\n\n" if new_para else "\n") + " ".join(x.text for x in row))
    return "".join(parts)


# ── Invisible text layer ─────────────────────────────────────────────────

def _clear_text(page: fitz.Page) -> None:
    """Remove a garbled text layer, keeping images and drawings."""
    page.add_redact_annot(page.rect)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                          text=fitz.PDF_REDACT_TEXT_REMOVE)


_FONT: fitz.Font | None = None


def write_text_layer(page: fitz.Page, rows: list[list[Line]]) -> None:
    """
    Invisible text over each OCR line, stretched to the line's width, in reading order.

    TextWriter with a Font object writes Unicode glyph ids (insert_text's 8-bit encoding turned "–" into "·").
    OCR boxes are in displayed coordinates: the baseline goes back to unrotated space through the derotation
    matrix and the text is turned by the inverse of its rotation part, on a writer sized to the displayed
    rect. Checked by rendering at 0/90/180/270 degrees: the ink lands on the OCR box every time.
    """
    global _FONT
    if _FONT is None:
        _FONT = fitz.Font("helv")
    d = page.derotation_matrix
    turn = ~fitz.Matrix(d.a, d.b, d.c, d.d, 0, 0)
    for row in rows:
        for ln in row:
            size = max(1.0, ln.h * 0.8)
            natural = _FONT.text_length(ln.text, fontsize=size)
            if natural <= 0:
                continue
            baseline = fitz.Point(ln.x0, ln.y1 - 0.2 * ln.h) * d
            tw = fitz.TextWriter(page.rect)
            tw.append(baseline, ln.text, font=_FONT, fontsize=size)
            tw.write_text(page, render_mode=3, morph=(baseline, fitz.Matrix((ln.x1 - ln.x0) / natural, 1) * turn))


# ── Whole document ───────────────────────────────────────────────────────

def read_pdf_isolated(path: str, progress=None) -> tuple[list[dict], dict]:
    """read_pdf in the limited child process (services/safe_parse.py), as every upload is parsed: a hostile PDF
    can hang the parser, and OCR renders page images. Progress messages come back from the child as it works."""
    from services import safe_parse

    page_texts, report = safe_parse.run_streaming("services.pages.read_pdf", path, progress=progress,
                                                  timeout_s=safe_parse.OCR_TIMEOUT_S, memory_mb=safe_parse.OCR_MEMORY_MB)
    return page_texts, report


def read_pdf(path: str, progress=None) -> tuple[list[dict], dict]:
    """
    Page texts for a PDF, OCRing scanned pages and writing their text layer into the file at `path`.
    Returns (page_texts, report): page_texts as ingestion expects ([{page, text}]), report with per-page kinds.
    In the API, call read_pdf_isolated.
    """
    from services.safe_parse import check_pages, check_text

    doc = fitz.open(path)
    check_pages(len(doc))
    infos = [classify(p) for p in doc]
    todo = [i for i, info in enumerate(infos) if info.kind == "scanned"]
    skipped = todo[OCR_MAX_PAGES:]
    todo = todo[:OCR_MAX_PAGES]
    texts: dict[int, str] = {}
    for n, i in enumerate(todo):
        if progress:
            progress(f"Reading scanned page {n + 1} of {len(todo)}")
        page = doc[i]
        try:
            lines = ocr_lines(page)
        except Exception:  # noqa: BLE001  (one unreadable page must not fail the document)
            logger.exception("OCR failed on page %d of %s", i + 1, path)
            lines = []
        rows = reading_order(lines, page.rect.width)
        texts[i] = paragraphs(rows)
        if infos[i].garbled:
            _clear_text(page)
        if rows:
            write_text_layer(page, rows)
        infos[i].lines = lines
    if todo:
        tmp = f"{path}.ocr.tmp"
        try:
            doc.save(tmp, garbage=3, deflate=True)
            doc.close()
            os.replace(tmp, path)
        except Exception:  # noqa: BLE001  (e.g. an encrypted file: index the OCR text, leave the file as is)
            logger.exception("could not write the OCR text layer into %s", path)
            if os.path.exists(tmp):
                os.remove(tmp)
            doc.close()
    else:
        doc.close()
    page_texts = []
    with fitz.open(path) as d:
        for i, page in enumerate(d):
            page_texts.append({"page": i + 1, "text": texts[i] if i in texts else page.get_text()})
    check_text(page_texts)
    kinds = ["ocr" if i in texts else ("skipped" if i in skipped else infos[i].kind) for i in range(len(infos))]
    return page_texts, {"kinds": kinds, "ocr_pages": len(texts), "skipped_pages": len(skipped)}
