"""Turn EvidenceItems into what a model actually sees (an image or a block of text)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PIL import Image, ImageDraw

from sagedoc.guard.injection import strip_instructions
from sagedoc.ingest.pdf import crop, region_text
from sagedoc.types import BBox, EvidenceItem, Modality


@dataclass
class EvidenceView:
    uid: str
    page_uid: str
    bbox: Optional[BBox]
    kind: str  # "image" | "text"
    zoom: float  # 1.0 = whole page; >1 = zoomed crop
    image: Optional[Image.Image] = None
    mask_sig: tuple = ()  # painted-over regions (part of the verifier cache key)
    text: str = ""  # for kind="text" the content; for kind="image" the hidden text layer (simulator only)


def _paint(img: Image.Image, boxes: list[BBox], within: Optional[BBox]) -> Image.Image:
    if not boxes:
        return img
    img = img.copy()
    d = ImageDraw.Draw(img)
    W, H = img.size
    ox0, oy0, ox1, oy1 = within or (0.0, 0.0, 1.0, 1.0)
    for x0, y0, x1, y1 in boxes:
        # map page-relative box into the (possibly cropped) image
        rx0, ry0 = (x0 - ox0) / (ox1 - ox0), (y0 - oy0) / (oy1 - oy0)
        rx1, ry1 = (x1 - ox0) / (ox1 - ox0), (y1 - oy0) / (oy1 - oy0)
        if rx1 < 0 or ry1 < 0 or rx0 > 1 or ry0 > 1:
            continue
        d.rectangle([rx0 * W - 2, ry0 * H - 2, rx1 * W + 2, ry1 * H + 2], fill="white")
    return img


def make_view(item: EvidenceItem, zoom_scale: float = 2.0) -> EvidenceView:
    page = item.page
    raw_text = region_text(page, item.bbox) if item.bbox else page.text
    if item.removed_text:
        raw_text, _ = strip_instructions(raw_text)
    zoom = 1.0 if item.bbox is None else zoom_scale / max(item.bbox[3] - item.bbox[1], 0.05)
    if item.modality == Modality.TEXT or (page.image is None and page.image_path is None):
        return EvidenceView(item.uid, page.uid, item.bbox, "text", zoom, None, text=raw_text)
    img = crop(page, item.bbox, zoom_scale) if item.bbox else page.load_image()
    img = _paint(img, item.mask_boxes, item.bbox)
    return EvidenceView(item.uid, page.uid, item.bbox, "image", zoom, img, mask_sig=tuple(item.mask_boxes), text=raw_text)
