import shutil

import pytest
from PIL import Image, ImageDraw, ImageFont

from sagedoc.ingest.pdf import load_pdf, region_text
from sagedoc.retrieval.bm25 import BM25Retriever

pytest.importorskip("pytesseract")
if not shutil.which("tesseract"):
    pytest.skip("tesseract binary not installed", allow_module_level=True)


def scanned_pdf(path):
    """Three pages that are pictures only, as a scanner would produce."""
    pages = []
    for line in ("Employee canteen opening hours and weekly menu", "Turbine inspection interval is 4500 hours",
                 "Visitor parking map and gate codes"):
        img = Image.new("RGB", (1240, 1754), "white")
        ImageDraw.Draw(img).text((120, 300), line, fill="black", font=ImageFont.load_default(44))
        pages.append(img)
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=150)


def test_auto_makes_scanned_pages_searchable(tmp_path):
    f = tmp_path / "scan.pdf"
    scanned_pdf(f)
    blind = load_pdf(f, dpi=72, ocr="pdf_text")
    seen = load_pdf(f, dpi=72, ocr="auto", cache_dir=str(tmp_path / "c"))
    assert all(not p.text for p in blind)
    r = BM25Retriever()
    r.index(seen)
    assert r.search("turbine inspection interval", 1)[0][0].page_no == 1
    assert seen[1].ocr and "4500" in region_text(seen[1], (0, 0, 1, 0.5))
    assert load_pdf(f, dpi=72, ocr="auto", cache_dir=str(tmp_path / "c"))[1].text == seen[1].text
