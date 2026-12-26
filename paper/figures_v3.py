"""Extra figures of the research version (v3) from results/*.json. python paper/figures_v3.py"""
from figures import BLUE, GREY, INK, J, ORANGE, OUT, SETS as V2_SETS, VIOLET, gain, plt, score

B, F, L = J("baseline_comparison.json"), J("failure_analysis.json"), J("look_again_rules.json")
minus = lambda t: t.replace("-", "−")  # noqa: E731
SETS = ("LongDocURL", "MMLongBench-Doc")
USES = ("LongDocURL", "LongDocURL, judged labels", "MMLongBench-Doc")

FULL = [*V2_SETS[:2], ("LongDocURL, judged labels", "LongDocURL, judged\nlabels, 1,038 questions")]
gain(J("judged_full/why_no_yield.json"), FULL, "gain_v3")
score(J("judged_full/matched_looks.json"), FULL, "score_v3")

# 1. six uses of the same looks
names = [("always look again (our loop)", "New answer, always"), ("keep the higher-scored of the two answers", "Higher-scored answer"),
         ("look again on low scores (targeted acquisition, as in BCEA)", "New answer, low scores only"),
         ("look again only after a refusal (ours)", "New answer, refusals only"), ("show only if both looks agree (self-consistency)", "Check: show if unchanged")]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), sharey=True, sharex=True)
for ax, s in zip(axes, USES):
    for i, (k, _) in enumerate(names):
        p, lo, hi = (100 * x for x in B[s][k]["yield_minus_one_look"])
        c, y = BLUE if k.startswith("show") else "#7b807c", len(names) - 1 - i
        ax.plot([lo, hi], [y, y], c=c, lw=2, solid_capstyle="round")
        ax.plot(p, y, "o", c=c, ms=7)
        ax.text(7.6, y, minus(f"{p:+.1f}"), va="center", ha="left", fontsize=8.5, color=INK)
    ax.axvline(0, c="#9a9a9a", lw=.8)
    ax.set_title(s, fontsize=9, color=INK, loc="left")
    ax.set_xlim(-4, 10.2)
axes[0].set_yticks(range(len(names))[::-1], [n for _, n in names])
fig.supxlabel("Yield at a 10% risk limit minus yield of one look, points (95% interval)", fontsize=8.5, color="#666666")
fig.tight_layout()
fig.savefig(OUT / "uses.png")

# 2. where answerable questions end
fig, ax = plt.subplots(figsize=(6.4, 1.85))
parts = (("right", "right", BLUE), ("wrong answer", "wrong, page was fetched", ORANGE), ("refused", "refused, page was fetched", VIOLET), ("page not fetched", "wrong or refused, page not fetched", GREY))
for i, s in enumerate(SETS):
    x = 0
    for k, n, c in parts:
        v = 100 * F[s]["end_points"][k][0]
        ax.barh(1 - i, v, left=x, height=.55, color=c, edgecolor="white", lw=1.5, label=n if i == 0 else None)
        ax.text(x + v / 2, 1 - i, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="white" if c in (BLUE, VIOLET) else INK)
        x += v
ax.set_yticks([1, 0], SETS)
ax.set_xlim(0, 100)
ax.set_xlabel("Percent of answerable questions, after looking again")
ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.42, 1.0), fontsize=8, handlelength=1, columnspacing=1.0)
fig.tight_layout()
fig.savefig(OUT / "ends.png")
