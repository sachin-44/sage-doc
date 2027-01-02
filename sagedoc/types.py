"""Plain data objects passed between the pipeline stages.

Everything is a small dataclass so it is easy to log, test and serialise.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from PIL import Image

# A bounding box in page-relative coordinates: (x0, y0, x1, y1), each in [0, 1].
BBox = tuple[float, float, float, float]
PDFIUM = threading.RLock()  # PDFium crashes if two threads use it at once: hold this around every call


class Modality(str, Enum):
    IMAGE = "image"  # the reader sees the page picture
    TEXT = "text"  # the reader sees the OCR / text-layer of the page


class Action(str, Enum):
    ANSWER = "answer"
    ABSTAIN = "abstain"
    ZOOM = "zoom"
    SWITCH_MODALITY = "switch_modality"
    RETRIEVE_MORE = "retrieve_more"
    CONFIRM = "confirm"


@dataclass
class Page:
    """One rendered page of one document."""

    doc_id: str
    page_no: int  # 0-based
    text: str
    image: Optional[Image.Image] = None
    image_path: Optional[str] = None
    pdf_path: Optional[str] = None  # lets us pull text from a zoomed region later
    width_pt: float = 0.0  # page size in PDF points
    height_pt: float = 0.0
    ocr: bool = False  # text came from OCR, so the PDF has no text layer to read regions from

    @property
    def uid(self) -> str:
        return f"{self.doc_id}#p{self.page_no}"

    def load_image(self) -> Image.Image:
        if self.image is None and self.image_path:
            self.image = Image.open(self.image_path).convert("RGB")
        if self.image is None and self.pdf_path:  # text-only ingest: render on demand, and do not keep it in memory
            import pypdfium2 as pdfium

            with PDFIUM:
                return pdfium.PdfDocument(self.pdf_path)[self.page_no].render(scale=110 / 72).to_pil().convert("RGB")
        if self.image is None:
            raise ValueError(f"No image for page {self.uid}")
        return self.image


@dataclass
class EvidenceItem:
    """A piece of evidence the reader is allowed to look at.

    It is either a whole page or a zoomed region of a page, shown as an image or as text.
    """

    page: Page
    modality: Modality = Modality.IMAGE
    bbox: Optional[BBox] = None  # None = whole page
    retrieval_score: float = 0.0
    flagged_injection: bool = False  # set by the guard; flagged items are never shown to the reader
    mask_boxes: list[BBox] = field(default_factory=list)  # regions painted over by the guard
    removed_text: list[str] = field(default_factory=list)  # instruction-like sentences the guard removed
    sanitized: bool = False  # guard painted over the injected region instead of dropping the page

    @property
    def uid(self) -> str:
        box = "" if self.bbox is None else "@" + ",".join(f"{v:.2f}" for v in self.bbox)
        return f"{self.page.uid}{box}:{self.modality.value}"


@dataclass
class Claim:
    text: str
    support: float = 0.0  # s(c, E) in [0, 1]
    evidence_uid: Optional[str] = None
    evidence_bbox: Optional[BBox] = None


@dataclass
class VerifierOutput:
    claims: list[Claim]
    injection_uids: list[str] = field(default_factory=list)  # evidence items that contain instructions
    best_page_uid: Optional[str] = None
    best_bbox: Optional[BBox] = None

    @property
    def score(self) -> float:
        """Answer confidence S = weakest claim support (0 if there are no claims)."""
        return min((c.support for c in self.claims), default=0.0)


@dataclass
class Step:
    """One record in the agent trace, kept for debugging, evaluation and the demo UI."""

    action: Action
    detail: str
    score: float
    draft: str


@dataclass
class AgentResult:
    question: str
    answer: Optional[str]  # None when the system abstains
    draft: str  # the last draft, kept even when abstaining (needed for calibration)
    score: float  # final post-acquisition score S
    answered: bool
    steps: list[Step]
    evidence: list[EvidenceItem]
    citations: list[Claim]
    blocked_injections: list[str]
    status: str = "uncalibrated"  # "answered", "abstained", or "uncalibrated" (no threshold exists, so nothing is approved)
    threshold: Optional[float] = None
    alpha: Optional[float] = None  # the risk limit behind the threshold, None if the threshold was set by hand
    notes: list[str] = field(default_factory=list)  # ways in which this case differs from the calibration data
