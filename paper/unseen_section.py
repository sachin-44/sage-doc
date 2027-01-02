"""Section 7 of both papers: the fixed tests on unseen documents. Every number is read from results/*.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = lambda p: json.loads((ROOT / "results" / p).read_text())  # noqa: E731
pt = lambda x: "0.0" if abs(100 * x) < 0.05 else f"{100 * x:+.1f}".replace("-", "−")  # noqa: E731
ci = lambda v: f"{pt(v[0])} [{pt(v[1])}, {pt(v[2])}]"  # noqa: E731
pc = lambda x, n=1: f"{100 * x:.{n}f}%"  # noqa: E731

F, A, P, W = J("confirmatory_unseen.json"), J("confirmatory_amendment.json"), J("protocol_2_first.json"), J("why_no_yield_unseen.json")["LongDocURL unseen"]
SH = J("shown_error_unseen.json")["unseen"]
tri = lambda d: [d["point"], d["lo"], d["hi"]]  # noqa: E731
ARM, REC, T = P["arms"], W["recalibrated"]["document|0.1"], W["transitions"]
YIELD, ACC = REC["yield_gain"], tri(F["accuracy_gain"])
VERDICT = {True: "<b>supported</b>", False: "<b>not supported</b>"}
pv = lambda p: f"p = {p:.3f}"  # noqa: E731

ABSTRACT = (f"<b>Confirmation.</b> On {P['questions']:,} questions from {P['documents']} unseen documents, with tests fixed in advance, looking again raised accuracy by {ci(ACC)} points and changed "
            f"yield by {ci(YIELD)}. The test that less than half of the accuracy gain becomes yield is supported (p = {A['H2b']['p']:.3f}).")


def section(table, number, second_protocol):
    h2b, h4, h5 = A["H2b"], A["H4"], A["H5"]
    rows = [
        ["H1. A score of 0.9 or more is worth less when it is reached only after looking again", ci(tri(F["H1"])), VERDICT[F["H1"]["hi"] < 0]],
        ["H2. Yield gains less than accuracy", ci(tri(F["H2"])), VERDICT[F["H1"]["hi"] < 0 and F["H2"]["hi"] < 0]],
        ["<b>H2b. Less than half of the accuracy gain becomes yield (the title rests on this)</b>", ci(tri(h2b)), f"{VERDICT[h2b['supported']]} ({pv(h2b['p'])})"],
        ["H4. An answer that replaced another keeps the lower score: yield over the last look", ci(tri(h4)), f"{VERDICT[h4['supported']]} ({pv(h4['p'])})"],
        ["H5. Questions answered at both looks change by under 3 points on balance", ci(tri(h5)), f"{VERDICT[h5['supported']]} ({pv(h5['p'])})"]]
    if second_protocol:
        r1, r2, r3, r3a = P["R1"], P["R2"], P["R3"]["R3_at_10"], P["R3"]["R3_average_of_limits"]
        rows += [
            ["R1. Looking again only after a refusal loses under 2 points of accuracy, with under 60% of the looks", f"{ci(r1['accuracy_minus_always'])}; {pc(r1['share_of_extra_looks'][0], 0)} of looks", VERDICT[r1["supported"]]],
            ["R2. That rule beats the same looks spent on the lowest scores", ci(r2["difference"]), VERDICT[r2["supported"]]],
            ["R3. The second look as a check raises yield over one look, at 10%", ci(r3["gain"]), f"{VERDICT[r3['supported']]} ({pv(r3['p'])})"],
            ["R3, average of the limits 5, 10, 15 and 20%", ci(r3a["gain"]), f"{VERDICT[r3a['supported']]} ({pv(r3a['p'])})"]]
    strict = sorted(A[k]["p"] for k in ("H2b", "H4", "H5"))
    assert all(p <= 0.05 / (3 - i) for i, p in enumerate(strict)), "rewrite the sentence on the stricter correction"
    curve = "; ".join(f"{int(float(a) * 100)}%: {ci(v['gain'])}" for a, v in P["risk_curve_always_minus_never"].items())
    one, last = (SH["at_the_10_limit"][k]["wrong_among_shown"][0] for k in ("one look", "last look"))
    r, a = T["refusal_to_answer"], T["answer_to_answer"]
    extra = "" if not second_protocol else f"""
<p><b>What to do with the looks.</b> Looking again only after a refusal kept the accuracy of the full loop with {pc(P['R1']['share_of_extra_looks'][0], 0)} of its extra looks (R1), and beat the same number of looks spent on low scores (R2). It is the one use of the looks that we recommend, and only for accuracy: its yield
differs from the full loop by {ci(P['yield_refusal_rule_minus_always'])}. <b>The check of Section 5.6 is not confirmed.</b> Its gain fell from +2.1 points on the old documents to {ci(P['R3']['R3_at_10']['gain'])}. It was the best of six rules there, so a smaller effect was to be expected. We no longer recommend it.</p>"""
    disclosure = "R1 to R3 were written after that, so they are not blind to it. " if second_protocol else ""
    return f"""<h2>7. Confirmation on unseen documents</h2>
<p><b>Protocol.</b> Before any run, the repository fixed the {P['documents']} LongDocURL PDFs that had never been used ({P['questions']:,} questions), the label rule, the seeds, the analysis scripts and H1, H2 and H3. H3 is the OCR test of Section 5.5. H2b, H4 and H5 were added with dates before any run, because H2 is likely to hold whenever accuracy rises.
The margin in H5 and the plan to test H2b on its own at 5%, with a Holm correction only over H4 and H5, were set after a dry run on the 160 old documents. {"A second protocol, fixed before the last third of the run, added R1 to R3. " if second_protocol else ""}All questions have a record, none failed, and each script was run once.</p>
{table(["Test, fixed in advance", "estimate, points", "verdict"], rows, f"<b>Table {number}.</b> Tests on {P['questions']:,} unseen questions, rule-based labels, 95% intervals.")}
<p><b>The main result holds.</b> Accuracy rose from {pc(ARM['never']['accuracy'])} to {pc(ARM["always (the system's loop)"]['accuracy'])}, a gain of {ci(ACC)} points. Certified yield went from {pc(ARM['never']['yield'])} to {pc(ARM["always (the system's loop)"]['yield'])}, a change of {ci(YIELD)}. No limit shows a clear change ({curve}). A stricter Holm correction over H2b, H4 and H5 together gives the same verdicts.
This does not show that yield cannot rise: the interval allows a gain of up to {100 * YIELD[2]:.1f} points.</p>
<p><b>The explanation holds too.</b> {r['n']} refusals became attempts, and {r['right_after']} of them were right. Among the {a['n']} questions answered at both looks, the number of right answers went from {a['right_before']} to {a['right_after']}. The share of right real answers that can be shown changed by {ci(REC['share_of_right_real_answers_shown']['gain'])} points. These counts are descriptions made after the tests.</p>{extra}
<p><b>Limits of this confirmation.</b> The documents come from the same benchmark, so it does not show transfer to other documents or systems. The labels are rule-based. A second label set, extracted by a language model, is planned in the protocol and not complete; on the old documents H2b held with rule-based labels and not with judged ones, so this check matters. At the 10% limit {pc(one, 0)} of the
shown answers were wrong with one look and {pc(last, 0)} after looking again.</p>
<p><b>Disclosures.</b> When one of the three parts ended, the run script printed its accuracy and an average risk score, and we saw them. No yield or per-question outcome was seen, and H1 to H5 were already fixed. {disclosure}The run took nine sessions with identical pipeline code, package versions and model revisions, and some of them ran on a second Kaggle account of the author.</p>"""
