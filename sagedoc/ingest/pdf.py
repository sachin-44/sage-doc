"""Stage 1: turn PDFs into Page objects (an image + text for every page).

We use pypdfium2 (Apache/BSD licence, no system packages needed) to render
pages and to read the PDF text layer. Scanned PDFs have no text layer, so
for those set `ingest.ocr: auto` (OCR only where the text layer is missing) or
`tesseract` (OCR every page). Both need the tesseract binary.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from sagedoc.types import BBox, Page


def _doc_id(path: Path) -> str:
    h = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:8]
    return f"{path.stem}-{h}"


def ocr_image(img: Image.Image) -> str:
    try:
        import pytesseract
    except ImportError as e:  # pragma: no cover - optional
        raise ImportError("pip install pytesseract (and install the tesseract binary)") from e
    return pytesseract.image_to_string(img)


MIN_TEXT = 50  # fewer characters than this in the text layer = treat the page as a scan
OCR_DPI = 200
OCR_CACHE = Path("data/ocr_cache")


def ocr_missing_text(path: Path, texts: dict[int, str]) -> dict[int, str]:
    """OCR the pages whose text layer is (nearly) empty. Results are kept in OCR_CACHE, one JSON per document."""
    need = [i for i, t in texts.items() if len(t.strip()) < MIN_TEXT]
    if not need:
        return {}
    cache = OCR_CACHE / f"{path.stem}.json"
    known = {int(k): v for k, v in json.loads(cache.read_text()).items()} if cache.exists() else {}
    todo = [i for i in need if i not in known]
    if todo:
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one core per tesseract process; we run several
        pdf = pdfium.PdfDocument(str(path))
        with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
            for b in range(0, len(todo), 16):  # small batches keep the rendered pages from filling memory
                batch = todo[b : b + 16]
                images = [pdf[i].render(scale=OCR_DPI / 72).to_pil().convert("RGB") for i in batch]
                known |= dict(zip(batch, ex.map(ocr_image, images)))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known))
    return {i: known[i] for i in need}


def load_pdf(path: str | Path, dpi: int = 144, ocr: str = "pdf_text", cache_dir: str | None = None,
             render: bool = True, only: "list[int] | None" = None) -> list[Page]:
    """render=False skips page images (fast text-only ingest, e.g. for text retrieval baselines).

    only: 0-based page numbers to load (others are skipped; page_no still counts from the real document).
    """
    path = Path(path)
    doc_id = _doc_id(path)
    pdf = pdfium.PdfDocument(str(path))
    pages: list[Page] = []
    out_dir = Path(cache_dir) / doc_id if cache_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for i in (range(len(pdf)) if only is None else sorted(j for j in only if 0 <= j < len(pdf))):
        pg = pdf[i]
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
        if ocr in ("pdf_text", "auto"):
            text = pg.get_textpage().get_text_range()
        elif ocr == "tesseract":
            img = img or pg.render(scale=dpi / 72).to_pil().convert("RGB")
            text = ocr_image(img)
        else:
            text = ""
        pages.append(
            Page(doc_id=doc_id, page_no=i, text=text.strip(), image=img,
                 image_path=str(img_path) if img_path else None,
                 pdf_path=str(path), width_pt=w, height_pt=h)
        )
    if ocr == "auto":
        found = ocr_missing_text(path, {p.page_no: p.text for p in pages})
        for p in pages:
            if len(found.get(p.page_no, "").strip()) > len(p.text):
                p.text = found[p.page_no].strip()
    return pages


def region_text(page: Page, bbox: BBox) -> str:
    """Text inside a page region. Uses the PDF text layer if we have it, else OCR on the crop."""
    if page.pdf_path:
        pdf = pdfium.PdfDocument(page.pdf_path)
        pg = pdf[page.page_no]
        x0, y0, x1, y1 = bbox
        # PDF coordinates start at the bottom-left; our bbox starts at the top-left.
        left, right = x0 * page.width_pt, x1 * page.width_pt
        top, bottom = (1 - y0) * page.height_pt, (1 - y1) * page.height_pt
        return pg.get_textpage().get_text_bounded(left=left, bottom=bottom, right=right, top=top).strip()
    try:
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
