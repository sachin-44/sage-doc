"""Demo UI: upload a PDF, ask a question, see the answer (or abstention), the look-again trace,
and the cited region drawn on the page.   Run: python app/gradio_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
from PIL import ImageDraw  # noqa: E402

from sagedoc.pipeline import SageDoc  # noqa: E402

sd = SageDoc.from_config(sys.argv[1] if len(sys.argv) > 1 else "configs/demo.yaml")
STATE = {"doc": None}


def load(pdf):
    STATE["doc"] = sd.add_pdf(pdf.name if hasattr(pdf, "name") else pdf)
    return f"Loaded {len(sd.docs[STATE['doc']])} pages"


def ask(q, lam):
    sd.set_threshold(lam)
    r = sd.ask(q, STATE["doc"])
    head = f"**Answer:** {r.answer}" if r.answered else f"**Abstained.** Best guess {r.draft!r} scored {r.score:.2f} < {lam:.2f}"
    trace = "\n".join(f"{i}. {s.action.value}: {s.detail} -> {s.draft!r} (S={s.score:.2f})" for i, s in enumerate(r.steps))
    if r.blocked_injections:
        trace += f"\n\nBlocked injected evidence: {r.blocked_injections}"
    img = None
    c = max(r.citations, key=lambda c: c.support, default=None)
    if c and c.evidence_uid:
        ev = next((e for e in r.evidence if e.uid == c.evidence_uid), None)
        if ev:
            img = ev.page.load_image().copy()
            box = c.evidence_bbox or ev.bbox
            if box:
                W, H = img.size
                ImageDraw.Draw(img).rectangle([box[0] * W, box[1] * H, box[2] * W, box[3] * H], outline="red", width=4)
    return head, trace, img


with gr.Blocks(title="SAGE-Doc") as demo:
    gr.Markdown("# SAGE-Doc: answer, abstain, or look again")
    pdf = gr.File(label="PDF")
    status = gr.Markdown()
    pdf.upload(load, pdf, status)
    q = gr.Textbox(label="Question")
    lam = gr.Slider(0, 1, value=0.45, step=0.01, label="Answer threshold (lambda, from calibration)")
    btn = gr.Button("Ask")
    ans, tr, im = gr.Markdown(), gr.Textbox(label="Look-again trace", lines=8), gr.Image(label="Cited region")
    btn.click(ask, [q, lam], [ans, tr, im])

if __name__ == "__main__":
    demo.launch()
