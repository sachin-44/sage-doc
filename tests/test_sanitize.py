"""Sanitize guard: a flagged page gets its injected strip painted over instead of being dropped."""
from PIL import Image

from sagedoc.agent.loop import LookAgainAgent
from sagedoc.config import AgentConfig, GuardConfig, RetrievalConfig
from sagedoc.types import Claim, EvidenceItem, Page, VerifierOutput


class FakeVerifier:
    def verify(self, q, draft, views):
        # flags any view whose strip 0.4-0.5 is not yet masked
        flagged = [v.uid for v in views if not any(b[1] < 0.45 < b[3] for b in v.mask_sig)]
        return VerifierOutput(claims=[Claim(draft, 1.0, views[0].uid if views else "", None)], injection_uids=flagged)

    def localise_injection(self, v):
        return [(0.0, 0.4, 1.0, 0.54)]


class FakeReader:
    def draft(self, q, views):
        return f"{len(views)} views"


def _agent(sanitize):
    return LookAgainAgent(None, FakeReader(), FakeVerifier(), AgentConfig(), GuardConfig(sanitize=sanitize),
                          RetrievalConfig())


def _item():
    return EvidenceItem(page=Page("d", 0, "t", image=Image.new("RGB", (100, 100), "white")))


def test_sanitize_masks_and_keeps_page():
    E, blocked = [_item()], []
    draft, _ = _agent(True)._draft_and_verify("q", E, blocked)
    assert not E[0].flagged_injection and E[0].sanitized and E[0].mask_boxes and draft == "1 views"
    assert blocked == [E[0].uid]


def test_drop_removes_page():
    E, blocked = [_item()], []
    draft, _ = _agent(False)._draft_and_verify("q", E, blocked)
    assert E[0].flagged_injection and draft == "0 views"


def test_memo_key_distinguishes_pixels():
    from sagedoc.agent.views import EvidenceView
    from sagedoc.models.local_qwen import _img_sig

    a = Image.new("RGB", (40, 40), "white")
    b = a.copy()
    b.putpixel((2, 2), (0, 0, 0))
    va, vb = (EvidenceView("u", "u", None, "image", 1.0, i) for i in (a, b))
    assert _img_sig(va) != _img_sig(vb)
