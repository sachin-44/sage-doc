"""Stage 1: turn PDFs into Page objects (an image + text for every page).

We use pypdfium2 (Apache/BSD licence, no system packages needed) to render
pages and to read the PDF text layer. Scanned or image-only pages have no text layer, so text
search cannot find them: 29 of the 135 MMLongBench-Doc PDFs are like that. `ingest.ocr: auto`
runs tesseract on exactly those pages (needs the tesseract binary); `pdf_text` never does.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from sagedoc.types import PDFIUM, BBox, Page

MIN_TEXT_CHARS = 50  # fewer characters than this in the text layer counts as "no text"
OCR_DPI = 200


def _doc_id(path: Path) -> str:
    h = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:8]
    return f"{path.stem}-{h}"


def ocr_image(img: Image.Image) -> str:
    try:
        import pytesseract
    except ImportError as e:  # pragma: no cover - optional
        raise ImportError("pip install pytesseract (and install the tesseract binary)") from e
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # tesseract's own threads slow it down on small machines
    return pytesseract.image_to_string(img)


def _ocr_page(pg, cache: Path | None) -> str:
    """OCR one page at 200 dpi (at most 2400 px on the long side), cached as a text file."""
    if cache and cache.exists():
        return cache.read_text(encoding="utf-8")
    w, h = pg.get_size()
    text = ocr_image(pg.render(scale=min(OCR_DPI / 72, 2400 / max(w, h))).to_pil().convert("L"))
    if cache:
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(cache)
    return text


def load_pdf(path: str | Path, dpi: int = 144, ocr: str = "pdf_text", cache_dir: str | None = None,
             render: bool = True, only: "list[int] | None" = None) -> list[Page]:
    """render=False skips page images (fast text-only ingest, e.g. for text retrieval baselines).

    only: 0-based page numbers to load (others are skipped; page_no still counts from the real document).
    """
    path = Path(path)
    doc_id = _doc_id(path)
    out_dir = Path(cache_dir) / doc_id if cache_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    with PDFIUM:
        pdf = pdfium.PdfDocument(str(path))
        wanted = range(len(pdf)) if only is None else sorted(j for j in only if 0 <= j < len(pdf))
    pages: list[Page] = []
    for i in wanted:
        with PDFIUM:  # released between pages, so a page can be shown while a long document loads
            pages.append(_load_page(pdf[i], i, path, doc_id, dpi, ocr, out_dir, render))
    return pages


def _load_page(pg, i: int, path: Path, doc_id: str, dpi: int, ocr: str, out_dir: Path | None, render: bool) -> Page:
    w, h = pg.get_size()
    img_path = out_dir / f"p{i:04d}.png" if out_dir else None
    if not render:
        img, img_path = None, None
    else:
        img = None
        if img_path and img_path.exists():
            try:
                img = Image.open(img_path).convert("RGB")
            except (OSError, ValueError):  # truncated cache file from an interrupted run: re-render
                img = None
        if img is None:
            img = pg.render(scale=dpi / 72).to_pil().convert("RGB")
            if img_path:  # atomic write, so an interrupted run never leaves a broken cache file
                tmp = img_path.with_suffix(".tmp.png")
                img.save(tmp)
                tmp.replace(img_path)
    used_ocr = ocr == "tesseract"
    if ocr in ("pdf_text", "auto"):
        text = pg.get_textpage().get_text_range()
        if ocr == "auto" and len(text.strip()) < MIN_TEXT_CHARS:
            text = f"{text.strip()} {_ocr_page(pg, out_dir / f'p{i:04d}.ocr.txt' if out_dir else None)}"
            used_ocr = True
    elif ocr == "tesseract":
        img = img or pg.render(scale=dpi / 72).to_pil().convert("RGB")
        text = ocr_image(img)
    else:
        text = ""
    return Page(doc_id=doc_id, page_no=i, text=text.strip(), image=img, image_path=str(img_path) if img_path else None,
                pdf_path=str(path), width_pt=w, height_pt=h, ocr=used_ocr)


def _one_at_a_time(f):
    @functools.wraps(f)
    def held(*a, **k):
        with PDFIUM:
            return f(*a, **k)
    return held


@_one_at_a_time
def region_text(page: Page, bbox: BBox) -> str:
    """Text inside a page region. Uses the PDF text layer if we have it, else OCR on the crop."""
    if page.pdf_path and not page.ocr:
        pdf = pdfium.PdfDocument(page.pdf_path)
        pg = pdf[page.page_no]
        x0, y0, x1, y1 = bbox
        # PDF coordinates start at the bottom-left; our bbox starts at the top-left.
        left, right = x0 * page.width_pt, x1 * page.width_pt
        top, bottom = (1 - y0) * page.height_pt, (1 - y1) * page.height_pt
        return pg.get_textpage().get_text_bounded(left=left, bottom=bottom, right=right, top=top).strip()
    try:
        if page.pdf_path:  # OCR from a fresh render, the stored page image may be too small to read
            pg = pdfium.PdfDocument(page.pdf_path)[page.page_no]
            img = pg.render(scale=OCR_DPI / 72).to_pil().convert("L")
            return ocr_image(img.crop((int(bbox[0] * img.width), int(bbox[1] * img.height),
                                       int(bbox[2] * img.width), int(bbox[3] * img.height)))).strip()
        return ocr_image(crop(page, bbox, scale=2.0))
    except Exception:  # no tesseract installed: fall back to the page's own text layer (e.g. SAGE-Inject pages)
        return page.text


def crop(page: Page, bbox: BBox, scale: float = 2.0) -> Image.Image:
    """Cut out a region and enlarge it, so a VLM can read small print (the 'zoom' tool)."""
    img = page.load_image()
    W, H = img.size
    x0, y0, x1, y1 = bbox
    box = (int(x0 * W), int(y0 * H), max(int(x1 * W), int(x0 * W) + 1), max(int(y1 * H), int(y0 * H) + 1))
    region = img.crop(box)
    return region.resize((int(region.width * scale), int(region.height * scale)), Image.LANCZOS)


@_one_at_a_time
def locate_text(page: Page, snippet: str, pad: float = 0.06) -> BBox | None:
    """Find `snippet` on the page via the PDF text layer and return a padded page-relative box."""
    if not page.pdf_path or not snippet.strip():
        return None
    tp = pdfium.PdfDocument(page.pdf_path)[page.page_no].get_textpage()
    searcher = tp.search(snippet.strip()[:60], match_case=False)
    hit = searcher.get_next()
    if hit is None:
        return None
    start, count = hit
    xs, ys = [], []
    for ci in range(start, start + count):
        l, b, r, t = tp.get_charbox(ci)
        if r > l:
            xs += [l, r]
            ys += [b, t]
    if not xs:
        return None
    W, H = page.width_pt, page.height_pt
    return (max(0.0, min(xs) / W - pad), max(0.0, 1 - max(ys) / H - pad),
            min(1.0, max(xs) / W + pad), min(1.0, 1 - min(ys) / H + pad))
