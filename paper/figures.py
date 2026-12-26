"""Paper figures from results/*.json. python paper/figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/fig"
OUT.mkdir(exist_ok=True)
J = lambda n: json.loads((ROOT / "results" / n).read_text())  # noqa: E731
M, C, S, Y = J("matched_looks.json"), J("coverage_study/coverage_study.json"), J("page_search.json"), J("why_no_yield.json")
BLUE, ORANGE, VIOLET, GREY, INK, MUTE = "#257de0", "#f47230", "#6a4ce2", "#cfd3ce", "#191919", "#666666"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9a9a", "xtick.color": MUTE, "ytick.color": INK, "axes.labelcolor": MUTE, "savefig.dpi": 220})
SETS = [("MMLongBench-Doc", "MMLongBench-Doc\n1,091 questions"), ("LongDocURL", "LongDocURL\n1,038 questions"),
        ("LongDocURL, judged labels", "LongDocURL, judged\nlabels, 627 questions")]


# 1. accuracy gain against gain at equal certified risk
def gain(Y, SETS, name="gain"):
    fig, ax = plt.subplots(figsize=(6.4, 2.35))
    for i, (k, lab) in enumerate(SETS):
        for dy, v, c, n in ((.17, Y[k]["recalibrated"]["document|0.1"]["real_answer_gain"], GREY, "right answers in all drafts"),
                            (-.17, Y[k]["recalibrated"]["document|0.1"]["yield_gain"], BLUE, "right answers it may show at a 10% risk limit")):
            p, lo, hi = (100 * x for x in v)
            y = 2 - i + dy
            c2 = "#7b807c" if c == GREY else c
            ax.plot([lo, hi], [y, y], c=c2, lw=2, solid_capstyle="round")
            ax.plot(p, y, "o", c=c2, ms=7, label=n if i == 0 else None)
            ax.text(hi + .35, y, f"{p:+.1f}".replace("-", "−"), va="center", fontsize=8.5, color=INK)
    ax.axvline(0, c="#9a9a9a", lw=.8)
    ax.set_yticks([2, 1, 0], [s[1] for s in SETS])
    ax.set_ylim(-.5, 2.5)
    ax.set_xlabel("Gain from looking again, percentage points (95% interval)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.42, 1.0), ncol=2, handletextpad=.3)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png")


gain(Y, SETS)


# 2. what a high score is worth
def score(M, SETS, name="score"):
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    for i, (k, lab) in enumerate(SETS):
        h = M[k]["high_score"]
        for dy, v, c, n in ((.17, h["first_look"], BLUE, "score reached at the first look"), (-.17, h["after_looking_again"], ORANGE, "score reached only after looking again")):
            nq, p, lo, hi = v[0], *(100 * x for x in v[1:])
            y = 2 - i + dy
            ax.plot([lo, hi], [y, y], c=c, lw=2, solid_capstyle="round")
            ax.plot(p, y, "o", c=c, ms=7, label=n if i == 0 else None)
            ax.text(hi + 1, y, f"{p:.0f}% of {nq}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks([2, 1, 0], [s[1] for s in SETS])
    ax.set_ylim(-.5, 2.5)
    ax.set_xlim(20, 90)
    ax.set_xlabel("Accuracy of answers with a verifier score of at least 0.9 (95% interval)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.42, 1.0), ncol=2, handletextpad=.3)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png")


score(M, SETS)

# 3. where the coverage goes
fig, ax = plt.subplots(figsize=(6.4, 1.85))
parts = (("calibrated", "answered", BLUE), ("lost_to_calibration", "few calibration documents", VIOLET),
         ("lost_to_ranking", "score mixes right and wrong", ORANGE), ("lost_to_reader_and_retrieval", "draft wrong or missing", GREY))
for i, k in enumerate(("MMLongBench-Doc", "LongDocURL")):
    x = 0
    for key, n, c in parts:
        v = 100 * C[k]["budget"]["0.1"][key]
        ax.barh(1 - i, v, left=x, height=.55, color=c, edgecolor="white", lw=1.5, label=n if i == 0 else None)
        ax.text(x + v / 2, 1 - i + (.42 if v < 5 else 0), f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                color="white" if c == BLUE and v >= 5 else INK)
        x += v
ax.set_yticks([1, 0], ["MMLongBench-Doc", "LongDocURL"])
ax.set_xlim(0, 100)
ax.set_xlabel("Percent of all questions, risk limit 10%")
ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.45, 1.0), fontsize=8, handlelength=1, columnspacing=1.1)
fig.tight_layout()
fig.savefig(OUT / "budget.png")

# 4. page search
fig, ax = plt.subplots(figsize=(6.4, 1.95))
rows = [("hybrid|text", "Keyword + meaning, no OCR"), ("hybrid|ocr", "Keyword + meaning, OCR"), ("rerank|ocr", "OCR + reranker")]
for i, (k, n) in enumerate(rows):
    for dy, key, c, lab in ((.17, "hit@4 other", GREY, "106 PDFs with text"), (-.17, "hit@4 blind", BLUE, "29 PDFs without a text layer")):
        p, lo, hi = (100 * x for x in S["methods"][k][key])
        ax.barh(2 - i + dy, p, height=.3, color=c, label=lab if i == 0 else None)
        ax.text(p + 1, 2 - i + dy, f"{p:.0f}%", va="center", fontsize=8.5, color=INK)
ax.set_yticks([2, 1, 0], [r[1] for r in rows])
ax.set_xlim(0, 100)
ax.set_xlabel("Answerable questions with an evidence page in the top 4")
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.42, 1.0), handlelength=1)
fig.tight_layout()
fig.savefig(OUT / "search.png")
