"""Build paper/SAGE-Doc_research_v3.pdf, the research version. The course version is build_paper.py (v2). Every measured result in the text and tables is read from results/*.json.

    python paper/figures_v3.py && python paper/build_paper_v3.py
"""
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = lambda n: json.loads((ROOT / "results" / n).read_text())  # noqa: E731
H3, OB = J("confirmatory_ocr.json"), J("ocr_breakdown.json")
M, C, S, Z = J("judged_full/matched_looks.json"), J("coverage_study/coverage_study.json"), J("page_search.json"), J("sanity_simulation.json")
Y, K = J("judged_full/why_no_yield.json"), J("supporting_counts.json")
MM, LD, LJ = M["MMLongBench-Doc"], M["LongDocURL"], M["LongDocURL, judged labels"]
CM, CL = C["MMLongBench-Doc"], C["LongDocURL"]
pc = lambda x, d=1: f"{100 * x:.{d}f}%"  # noqa: E731
pt = lambda x: "0.0" if abs(100 * x) < 0.05 else f"{100 * x:+.1f}".replace("-", "−")  # noqa: E731
ci = lambda v: f"{pt(v[0])} [{pt(v[1])}, {pt(v[2])}]"  # noqa: E731
YM, YL, YJ = Y["MMLongBench-Doc"], Y["LongDocURL"], Y["LongDocURL, judged labels"]
SETS = (YM, YL, YJ)
rc = lambda k, a="0.1", w="document": k["recalibrated"][f"{w}|{a}"]  # noqa: E731
sh = lambda k: rc(k)["share_of_right_real_answers_shown"]  # noqa: E731
ce = lambda k, a="0.1": k["certified"][a]  # noqa: E731
inj, lp = K["injection"], K["logged_page_hit"]["no_text_layer"]
h3 = [H3["H3"][k] for k in ("point", "lo", "hi")]
lg = K["learned_score_gain_same_questions"]
BC, FA, LR, SA = J("baseline_comparison.json"), J("failure_analysis.json"), J("judged_full/look_again_rules.json"), J("statistics_audit.json")
bL, bM, bJ = BC["LongDocURL"], BC["MMLongBench-Doc"], BC["LongDocURL, judged labels"]
AGREE, REF, LOW, ALW, ONE = ("show only if both looks agree (self-consistency)", "look again only after a refusal (ours)",
                            "look again on low scores (targeted acquisition, as in BCEA)", "always look again (our loop)", "one look (selective prediction with risk control)")
TRIG = "trained trigger, same number of looks (cross-fitted)"
SECOND = ROOT / "results/protocol_2_second.json"
G = json.loads(SECOND.read_text()) if SECOND.exists() else None
FIRST = ROOT / "results/protocol_2_first.json"  # written only after the unseen runs are complete


def table(head, rows, cap):
    return ("<table><caption>" + cap + "</caption><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")


def fig(n, cap):
    return f'<figure><img src="fig/{n}.png" alt=""><figcaption>{cap}</figcaption></figure>'


bm, bl = CM["budget"]["0.1"], CL["budget"]["0.1"]
er = CM["errors_on_answerable"]
R = lambda k, rule, a="0.1": C[k]["rules"][a][rule]  # noqa: E731
P = lambda k, pair, what, a="0.1": C[k]["paired"][a][pair][what]  # noqa: E731
h = S["methods"]
hy, ho, ro = h["hybrid|text"], h["hybrid|ocr"], h["rerank|ocr"]
sim = Z

refs = [
 "J. Xu et al. Look Again Before You Abstain: Budgeted Conformal Evidence Acquisition for Reliable Vision-Language Models. arXiv:2606.16667, 2026.",
 "J. Opoku, D. Banahene. ToolChain-CRC: Conformal Risk Control for Agentic AI Under Retrieval and Tool-Use Drift. arXiv:2606.18467, 2026.",
 "M. Hegazy, M. I. Jordan, A. Dieuleveut. Valid Stopping in Adaptive Generator-Verifier Loops. arXiv:2610.06432, 2026.",
 "Z. Guo et al. Whose Risk Is It? Session-Level Risk Control for Selective Answering When Users Rephrase After a Refusal. arXiv:2612.03821, 2026.",
 "V. Kotte. When Can Risk Control Certify LLM Outputs? Feasibility under Abstention Budgets. arXiv:2606.29054, 2026.",
 "B. Gurram. Valid Per-Field Selective Risk Control for Document Extraction. arXiv:2608.14639, 2026.",
 "M. A. Rehman, C.-K. Yeh. Adaptive Retrieval, Selective Answers: Evaluating Conformal Factuality in Agentic RAG. arXiv:2610.34872, 2026.",
 "P. Chhikara. Evaluating Confidence-Gated Retrieval with Matched Trajectory Replay. arXiv:2608.26846, 2026.",
 "X. Zhou et al. Adaptive Stopping for Multi-Turn LLM Reasoning. arXiv:2604.01413, 2026.",
 "A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, T. Schuster. Conformal Risk Control. ICLR, 2024.",
 "A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei. Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. arXiv:2110.01052, 2021.",
 "Y. Ma et al. MMLongBench-Doc: Benchmarking Long-context Document Understanding with Visualizations. NeurIPS, 2024.",
 "C. Deng et al. LongDocURL: a Comprehensive Multimodal Long Document Benchmark Integrating Understanding, Reasoning, and Locating. ACL, 2025.",
 "S. Bai et al. Qwen2.5-VL Technical Report. arXiv:2502.13923, 2025.",
 "J. Chen et al. BGE M3-Embedding. arXiv:2402.03216, 2024.",
 "K. E. Ak et al. An Empirical Study of VLM Pipelines for Long-Document QA. arXiv:2609.29933, 2026.",
 "Locating Failure in Visually Rich Document Understanding Systems: an Empirical Attribution. arXiv:2608.07943, 2026.",
 "Q. Xia et al. Found but Not Read: When Extracted Text Closes the Retrieval-Reading Gap in Document Vision-Language Models. arXiv:2610.02880, 2026.",
 "N. Madhusudhan, V. Yadav, A. Lacoste. Knowing When Not to Answer: Evaluating Abstention in Multimodal Reasoning Systems. arXiv:2604.14799, 2026.",
 "K. Hines et al. Defending Against Indirect Prompt Injection Attacks With Spotlighting. arXiv:2403.14720, 2024.",
 "Z. Jia et al. BalanceRAG (two-stage cascades with retrieval at a certified risk). arXiv:2605.20084, 2026.",
 "R. Xie, D. Gopinath, D. Qiu, D. Lin, H. Sun, S. Potdar, B. Dhingra. Over-Searching in Search-Augmented Large Language Models. arXiv:2601.05503, 2026.",
 "M. Asenov, K. Benkirane, D. Goldwater, A. Ghodsi. Retrieval or Representation? Reassessing Benchmark Gaps in Multilingual and Visually Rich RAG. arXiv:2603.04238, 2026.",
 "K. Dong et al. MMDocIR: Benchmarking Multimodal Retrieval for Long Documents. arXiv:2501.08828, 2025.",
 "A. Thakur, A. Saparov, B. Ribeiro. DeclineCraft: A RAG Abstention Benchmark for Jointly Measuring Combined Retrieval and Parametric Knowledge. arXiv:2610.28340, 2026.",
 "T. N. Do, T. A. Nguyen, L. V. Truong. Look Again, Then Trust: Question-Conditioned Zooming for Low-Resolution VLM Inference. arXiv:2612.05322, 2026.",
 "D. Yang, L. Zeng, J. Rao, Y. Zhang. Knowing You Don't Know: Learning When to Continue Search in Multi-round RAG through Self-Practicing. SIGIR, 2025.",
 "J. Park, S. Cho, J.-Y. Lee. Stop-RAG: Value-Based Retrieval Control for Iterative RAG. arXiv:2510.14337, 2025.",
 "A. Kieback et al. TASR: Training-Free Adaptive Stopping for Iterative Retrieval. arXiv:2606.13814, 2026.",
 "S. Julka. When Confidence Takes the Wrong Path: Diagnosing Retrieval-State Lock-In in RAG. arXiv:2606.22728, 2026.",
 "V. Franc, D. Prusa, V. Voracek. Optimal Strategies for Reject Option Classifiers. JMLR 24(11), 2023.",
 "M. Zhang. MMLongBench-Doc-V2: A Corrected-Annotation, Semantics-Aware Revision of MMLongBench-Doc. arXiv:2608.03397, 2026.",
 "A. Kamath, R. Jia, P. Liang. Selective Question Answering under Domain Shift. ACL, 2020.",
]

T2 = YL["transitions"]
gL, gM = bL["groups"], bM["groups"]
xJ = LR["LongDocURL, judged labels"]["exchange"]
xL, sL, sM = LR["LongDocURL"]["exchange"], FA["LongDocURL"]["search_against_reading"], FA["MMLongBench-Doc"]["search_against_reading"]
liL = FA["LongDocURL"]["wrong_with_page_by_answer_kind"]["List"]
if FIRST.exists():
    sys.exit("The unseen results exist: write their section before building this version.")
VERSION = "26 December 2026"
STATUS = "The main run on unseen documents is two thirds complete and sealed. Results on old documents are exploratory, except H3 (Section 5.5)."
ABSTRACT_NEW = "Their tests on 236 unseen documents were fixed before that run was complete."
SD = json.loads((ROOT / "results/second_system_describe.json").read_text()) if G else None
if G:
    ABSTRACT_NEW += (f" A second, unrelated system was tested on {G['questions']} questions from {G['documents']} of the unseen documents: accuracy rose by {ci(G['G1']['accuracy_gain'])} points and yield changed by "
                     f"{ci(G['G1']['yield_gain'])}, but none of its four tests, fixed in advance, was supported after correction, including the check.")
SE = J("shown_error.json")
SECOND_READING = "" if not G else f"""<p><b>Result.</b> None of the four tests is supported. G1 has the predicted sign, with an uncorrected interval on the predicted side, but its p-value misses the first Holm step (0.0125). Looking again raised accuracy by {ci(G['G1']['accuracy_gain'])} points and changed yield by {ci(G['G1']['yield_gain'])}. The check, our most promising exploratory rule, gained {ci(G['G2']['difference'])}: this neither confirms nor rules out the gain seen on LongDocURL with the first system. G3 fails because the refusal rule gave up part of the accuracy gain here. G4 gives no sign that agreement after new pages is worth more than agreement after a plain redraft; the estimate points the other way.</p>
<p><b>Description, after the tests.</b> Changed answers were again less reliable. After look 2, {SD['look2']['same_right_of'][0]} of {SD['look2']['same_right_of'][1]} repeated answers were right, against {SD['look2']['changed_right_after_of'][0]} of {SD['look2']['changed_right_after_of'][1]} changed ones. After a redraft the split was much the same ({SD['redraft']['same_right_of'][0]} of {SD['redraft']['same_right_of'][1]} against {SD['redraft']['changed_right_after_of'][0]} of {SD['redraft']['changed_right_after_of'][1]}), so in this system most of that signal needs no new evidence. The source of the accuracy gain also differs: refusals account for a net {SD['refused_first']['right_after'] - SD['refused_first']['right_first']} of the {SD['look2']['fixed'] - SD['look2']['broke']} additional right answers, where in the first system they account for nearly all. The finding that the gain comes from refusals is therefore not general.</p>"""
SECOND_TEXT = ""
if G:
    ok = lambda k: "<b>supported</b>" if G[k]["supported"] else "<b>not supported</b>"  # noqa: E731
    pv = lambda k: f"p = {G[k]['p']:.3f}"  # noqa: E731
    A = G["arms"]
    names = (("One look", "never"), ("Redraft on the same pages", "redraft, no new evidence"), ("Look 2, always", "always (the system's loop)"), ("Look 2 after a refusal", "only after a refusal"),
             ("Check: show if a redraft agrees", "show only if a redraft agrees"), ("Check: show if look 2 agrees", "show only if both looks agree"))
    curve = lambda c: "; ".join(f"{int(float(a) * 100)}%: {ci(v['gain'])}" for a, v in G[c].items())  # noqa: E731
    SECOND_TEXT = f"""<h3>5.8 A second system on unseen documents</h3>
<p><b>Design.</b> To see whether this is a quirk of one reader and one verifier, we built a system that shares no model with the first. Gemma 4 26B reads page images found by keyword search and states three candidate answers with their chances; the stated chance is the score. Every question gets a first look at four pages, a redraft on the same four pages, and a second look at those and two more. The design, the
document order, the stopping time and four tests were fixed before it saw any unseen document (docs/PROTOCOL_2.md, part B). The run covers {G['questions']:,} questions on {G['documents']} of the 236 unseen PDFs. The clock ended it, not a result.</p>
{table(["Rule, α = 0.10", "accuracy", "certified yield"], [[n, pc(A[k]['accuracy']), pc(A[k]['yield'])] for n, k in names], "<b>Table 6.</b> The second system on unseen documents. Automatic labels.")}
{table(["Test, fixed in advance", "estimate, points", "Holm-corrected verdict"], [
 ["G1. Accuracy rises, and yield by less than half of it", f"accuracy {ci(G['G1']['accuracy_gain'])}; yield minus half {ci(G['G1']['yield_gain_minus_half_accuracy_gain'])}", f"{ok('G1')} ({pv('G1')})"],
 ["G2. Look 2 as a check raises yield over one look", ci(G['G2']['difference']), f"{ok('G2')} ({pv('G2')})"],
 ["G3. Looking again only after a refusal loses under 2 points of accuracy, with under 60% of the looks", f"{ci(G['G3']['accuracy_minus_always'])}; {pc(G['G3']['share_of_extra_looks'][0], 0)} of looks", f"{ok('G3')} ({pv('G3')})"],
 ["G4. Agreement after new pages beats agreement after a redraft", ci(G['G4']['difference']), f"{ok('G4')} ({pv('G4')})"]], "<b>Table 7.</b> Pre-specified tests. A failed test here is weak evidence of no effect, because the intervals for yield are about 12 points wide. An effect would have to be near 9 points to be found 80% of the time. We had expected 5.")}
{SECOND_READING}"""
sw = lambda n, arm: SE[n]["at_the_10_limit"][arm]["wrong_among_shown"][0]  # noqa: E731
shown_rows = [[f"{lab}, {int(float(t) * 100)}%", pc(x["one look"]["yield"][0]), ci(x["last look"]["yield_minus_one look"]), ci(x["check"]["yield_minus_one look"])]
              for lab, n in (("LongDocURL", "LongDocURL"), ("LongDocURL judged", "LongDocURL, judged labels"), ("Second system", "second system")) for t, x in SE[n]["matched"].items() if t in ("0.10", "0.20", "0.30", "0.40")]
body = f"""
<h1>Accuracy Is Not Yield: Second Looks in Risk-Controlled Document Question Answering</h1>
<p class="by">Sachin<br>Research version, {VERSION}. {STATUS}</p>
<div class="abs"><b>Abstract.</b> Document question-answering agents often look at the evidence again before they answer: they zoom, switch
from page image to page text, or fetch more pages. This is usually judged by accuracy. A system that must keep its wrong answers under a limit
should also be judged by how many right answers it may still show. We compare one look with up to four looks on the same questions,
models and first pages, with the answer-or-abstain threshold calibrated for each by conformal risk control over whole documents. On
{LD['questions']:,} LongDocURL questions, looking again raises accuracy by {100*rc(YL)['accuracy_gain'][0]:.1f} points (95% interval {100*rc(YL)['accuracy_gain'][1]:.1f} to {100*rc(YL)['accuracy_gain'][2]:.1f}), while the right answers the system may show
at a 10% risk limit (wrong shown answers as a share of all questions; the certified yield) change by {pt(rc(YL)['yield_gain'][0])} points ({pt(rc(YL)['yield_gain'][1])} to {pt(rc(YL)['yield_gain'][2])}). The logs show why. The net gain comes from {T2['refusal_to_answer']['n']} refusals that became attempts, of which
{T2['refusal_to_answer']['right_after']} were right. Among the {T2['answer_to_answer']['n']} questions answered at both looks, the number of right answers went from {T2['answer_to_answer']['right_before']} to {T2['answer_to_answer']['right_after']}. The new answers that pass the old threshold are right about as often as
they are wrong, which is close to the price of keeping the risk limit. With model-judged labels the gap between accuracy and yield is smaller and not clear at the 95% level. <b>The same looks are worth more as a check.</b> If the last answer may be shown only when it equals the first, yield rises by {ci(bL[AGREE]['yield_minus_one_look'])} points over one look with rule-based labels and by {ci(bJ[AGREE]['yield_minus_one_look'])} with model-judged labels, at no
extra model cost over the full loop. Looking again only after a refusal keeps the accuracy of the full loop ({ci(bL[REF]['accuracy_minus_always'])}) with {100*bL[REF]['extra_looks']:.0f}% of its extra looks. On {MM['questions']:,} MMLongBench-Doc questions none of these rules changes yield detectably.
These results come from logs that we had read. {ABSTRACT_NEW} An OCR run specified in advance did not raise accuracy on scanned PDFs ({ci(h3)} points).</div>

<h2>1. Introduction</h2>
<p>Consider a question about a travel guide: how many days are recommended for the “top itineraries”? Our system first drafts “4”, which is right, with a
verifier score of 0.75. That is under its stopping level, so it zooms in on a page, drafts “2”, and the score rises to 0.94. The second draft is wrong. A system
that trusts the score would now give the wrong answer with more confidence than it had in the right one.</p>
<p>This paper asks what such extra looks are worth. The setting is question answering over long PDFs with tables, charts and scans, where the system may
answer or abstain and must keep the rate of wrong answers under a chosen limit. Accuracy counts every right draft. Under a limit, each wrong answer shown uses up part of a budget, so the system may show only the drafts whose
scores separate them well enough. We count the right answers it may show at a calibrated risk and call that share the <b>certified yield</b>.</p>
<p>Our contributions are empirical:</p>
<ol><li>A comparison of one look and several looks at equal certified risk on long visual documents, on two benchmarks and {MM['questions'] + LD['questions']:,} questions, with documents as the unit of calibration and of uncertainty. Extra looks add right drafts, and we detect no gain in yield at a 10% limit (Section 5.1).</li>
<li>An account of why. An identity splits any change in yield into right answers gained at the old threshold and right answers given back to restore the limit (Section 3), and the logs show both parts. The net gain comes from refusals that turn into attempts, and the fall in the share of right answers that can be shown is about the size that this dilution would cause (Section 5.2).</li>
<li>A breakdown of lost coverage into calibration, score and drafts (Section 5.4), and a page-search failure on PDFs without a text layer (Section 5.5).</li>
<li>A comparison of seven ways to use the same looks, including our versions of published ideas. The second look is worth more as a check of the first answer than as a source of new ones (Section 5.6).</li>
<li>Two negative results: a learned acceptance score whose clear gain disappears under better labels, and early stopping that is valid but saves little (Section 5.7).</li></ol>
<p>We do not claim new theory. Section 3 states the guarantees we use and where they come from.</p>

<h2>2. Related work</h2>
<p><b>Extra steps at equal risk.</b> This comparison has been made before in other settings. Xu et al. [1] calibrate after acquiring image crops. In their Table 1, at a 10% limit, coverage is 0.23 without acquisition, 0.22 when every claim gets
the full budget and 0.32 when acquisition is targeted. Jia et al. [21] report accepted correct answers at equal risk for a language model alone, with retrieval, and for a cascade of the two. We bring the comparison to long documents, where questions are clustered, set the
gain in yield against the gain in accuracy, and trace the difference to single questions.</p>
<p><b>More evidence, fewer refusals.</b> Xie et al. [22] find that search raises accuracy on answerable questions from 55.5% to 68.8% and lowers correct abstention from 54.7% to 47.7%, averaged over models. We see the same trade on MMLongBench-Doc and show what it costs under a risk limit. Models rarely abstain unprompted [19]. DeclineCraft [25] finds the same for iterative text retrieval: accuracy hardly moves
while correct abstention falls in most settings. That accuracy alone is the wrong measure of extra retrieval is therefore known. We add what it costs under a certified limit on long visual documents, and what to do with the looks instead.</p>
<p><b>When to look again, and stability as a signal.</b> Trained critics and value functions decide when to retrieve again [27, 28], and repeated answers can stop a text retrieval loop [29]. Do et al. [26] are closest to Section 5.6: they re-read a region of a single image, document pages included, at full resolution and show that an answer that stays the
same deserves more trust. There “right” means equal to the full-image answer, and their tests of cheaper risk-controlled cascades were negative. We measure correctness against reference answers, on long documents with page search, and compare the same looks as new answers and as a check. Julka [30] shows that repeated answers from unchanged evidence can agree on the same error,
which is why our second system has a redraft arm (Section 5.8).</p>
<p><b>Risk control for adaptive systems.</b> Opoku and Banahene [2] apply conformal risk control to complete agent runs. Hegazy et al. [3] and Guo et al. [4] give guarantees that hold
for any stopping time, for generator-verifier loops and for users who rephrase a refused question; Guo et al. also show that risk grows with
retries when each attempt is certified alone. Zhou et al. [9] control answer sets over several turns. Kotte [5] derives the least abstention any valid rule needs, and Gurram [6]
shows that questions clustered in documents break question-level guarantees.</p>
<p><b>Scores after retrieval.</b> Rehman and Yeh [7] study conformal factuality after agentic text retrieval and state that they do not isolate the
retrieval. Chhikara [8] replays stored trajectories and finds that a confidence map fitted before retrieval misjudges answers after three retrievals. That is the
closest result to Section 5.3. It concerns text questions and has no certified limit.</p>
<p><b>Long-document question answering.</b> Recent systems reach 0.51 to 0.63 accuracy on MMLongBench-Doc [16], well above ours. Failure analyses with gold pages exist for both benchmarks [17]. That transcription, not the
retriever, explains much of the gap between text and visual search is known from another benchmark [23], and MMDocIR [24] compares OCR text, model-written text and visual retrievers on queries taken from MMLongBench-Doc. Xia et al. [18] add OCR text to the reader&#8217;s input.</p>

<h2>3. Problem and guarantees</h2>
<p>Document <i>i</i> comes with <i>m<sub>i</sub></i> questions. For question <i>j</i>, look <i>t</i> = 0, …, <i>T</i> gives a draft, a score <i>S<sub>ijt</sub></i> in [0, 1] and an error <i>W<sub>ijt</sub></i> in {{0, 1}}. The loop's own behaviour never depends on the decision threshold λ.
A rule <i>shows</i> a draft only if its score is at least λ and otherwise abstains.</p>
<p><b>Assumption.</b> Documents, each with all its questions and looks, are exchangeable. Questions in one document may depend on each other in any way.</p>
<p><b>Quantities.</b> Let <i>A</i> mean “an answer was shown”. <i>Coverage</i> is P(<i>A</i>). <i>Risk</i> is P(<i>A</i> and wrong), over all questions. <i>Selective error</i> is P(wrong | <i>A</i>). <i>Accuracy</i> is the share right when everything is answered.
<i>Certified yield</i> at limit α is P(<i>A</i> and right) for the rule calibrated to risk α. A risk of 10% is not 90% accuracy among shown answers: at 10% risk and 20% coverage, half of the shown answers may be wrong.</p>
<div class="prop"><b>Proposition 1 (documents, any stopping rule).</b> Let ℓ<sub>i</sub>(λ) = (1/<i>m<sub>i</sub></i>) Σ<sub>j</sub> max<sub>t</sub> 1[<i>S<sub>ijt</sub></i> ≥ λ] <i>W<sub>ijt</sub></i>, let Λ be a fixed finite grid that includes +∞, and let
λ̂ be the smallest λ in Λ (or +∞ if there is none) with (Σ<sub>i≤n</sub> ℓ<sub>i</sub>(λ) + 1)/(<i>n</i> + 1) ≤ α. Then, for a new exchangeable document, every rule that shows only drafts scoring at least λ̂ has expected per-document risk at most α, whatever makes it stop.</div>
<div class="prop"><b>Proposition 2 (question-weighted).</b> Suppose <i>m<sub>i</sub></i> ≤ <i>m</i><sub>max</sub>, fixed in advance. Let <i>Z<sub>i</sub></i>(λ) = Σ<sub>j</sub> (max<sub>t</sub> 1[<i>S<sub>ijt</sub></i> ≥ λ] <i>W<sub>ijt</sub></i> − α), and let λ̂ be the smallest λ in Λ (or +∞) with
Σ<sub>i≤n</sub> <i>Z<sub>i</sub></i>(λ) + (1 − α)<i>m</i><sub>max</sub> ≤ 0. Then E[number of wrong answers shown] ≤ α E[number of questions] for the new document.</div>
<div class="prop"><b>Proposition 3 (ceiling).</b> A rule with risk at most α has coverage at most <i>a</i> + α, where <i>a</i> is the share of questions for which the draft it would show is right.</div>
<p>Propositions 1 and 2 are conformal risk control [10] applied to two document-level losses; the maximum over looks is the envelope idea of [3, 4]. Proposition 3 is a case of the floor in [5]. Proofs are in the appendix. With a
single look the maximum disappears, and that is the rule used for all comparisons below unless we say otherwise. Learn then Test [11] can bound the selective error with high probability. On our logs, at limits up to 20%, it never allows an answer, because even the best-scoring answers are wrong too often.</p>
<p><b>When accuracy rises and yield does not.</b> Let R<sub>k</sub>(t) and W<sub>k</sub>(t) be the shares of all questions with a right or a wrong answer scoring at least t, for one look (k = 0) and after looking again (k = 1), and let t<sub>k</sub> be the threshold that meets the limit. Then</p>
<p style="text-align:center"><i>yield gain</i> = [R<sub>1</sub>(t<sub>0</sub>) − R<sub>0</sub>(t<sub>0</sub>)] − [R<sub>1</sub>(t<sub>0</sub>) − R<sub>1</sub>(t<sub>1</sub>)].</p>
<p>The first bracket is what the old threshold would gain, the second what the stricter threshold gives back. If both rules use the whole limit, yield rises exactly when the new answers above the old threshold have better odds of being right than ρ, the right answers lost for each wrong answer removed. If looking again only multiplied attempts of the same quality,
yield would grow by the fraction 1 − ρ/ρ̄ of the growth in accuracy, where ρ̄ is the odds of being right among all shown answers. A score that cannot rank has ρ = ρ̄, and then no number of attempts raises yield. These are elementary consequences of the usual reject-option setting [31]; proofs and counterexamples in both directions are in the repository (docs/THEORY.md).</p>
<p><b>What the guarantee does not say.</b> It holds on average over calibration sets and documents. It is not a statement about one calibration set, one document, one question type, or shown answers alone, and it fails if new documents differ from the calibration documents.
In {sim['trials']:,} simulated repetitions with dependent questions and unequal documents, the rule of Proposition 1 has document risk {sim['per_document']['document_risk']:.3f} at α = 0.10. Calibrating on the last look and then stopping early, a natural shortcut, gives {sim['last_look_calibration']['document_risk']:.3f}.</p>

<h2>4. System and set-up</h2>
<p><b>Loop.</b> BM25 and bge-m3 [15] rankings are merged and the top four pages go to a Qwen2.5-VL-7B reader [14]. A Qwen2.5-VL-3B verifier gives the probability of “yes” that the evidence supports the draft; the
score is that of the weakest claim. If the score is under 0.9, or the draft is “Not answerable”, the system zooms in, then switches page images and page text, then fetches two more pages, and drafts again each time. Both models run in 4 bits on two free T4 GPUs.</p>
<p><b>Matched comparison.</b> “One look” is the first draft and score of each run. “Looking again” is the last draft and score of the same run. Reader, verifier, first pages and questions are therefore identical, and only the extra looks differ. The mean number of looks is {MM['looks_mean']:.1f} on MMLongBench-Doc and {LD['looks_mean']:.1f} on LongDocURL.</p>
<p><b>Data.</b> MMLongBench-Doc [12]: all {MM['questions']:,} questions on {MM['documents']} PDFs, {pc(CM['unanswerable_rate'],0)} of them unanswerable. LongDocURL [13]: a seeded sample of {LD['documents']} PDFs with {LD['questions']:,} questions. <b>Labels.</b> On MMLongBench-Doc, Gemini
extracts a short answer that is matched by rule. LongDocURL uses rule matching on the raw draft, and extraction by Gemini as a second label set for all {LJ['questions']:,} questions. The two label sets disagree on 120 of the 1,038 final drafts. The course version of this paper had only 627 of these labels; the numbers here replace them.</p>
<p><b>Statistics.</b> Thresholds are calibrated on a random half of the documents and applied to the other half. Points average 400 splits. For intervals we resample whole documents {Y['boots']:,} times and recompute the thresholds
inside each resample over 20 splits, so the uncertainty of calibration is included. The splits are not treated as independent experiments. The guarantee weights documents equally, while accuracy and yield weight questions equally, so we also repeat the main comparison with risk matched per question.
“Right real answers” leaves out correct “Not answerable” drafts, which this verifier never scores high enough to show.</p>
<p><b>Status.</b> These logs were read while the questions were being formed, so every result here is exploratory, except H3 in Section 5.5. A protocol, a document list and an analysis script were fixed before any confirmatory run (Section 7).</p>

<h2>5. Results</h2>
<h3>5.1 More right drafts, no detectable gain in yield</h3>
{fig("gain_v3", "<b>Figure 1.</b> What looking again adds, measured two ways on the same runs. Correct refusals are not counted in either measure.")}
{table(["", "MMLongBench-Doc", "LongDocURL", "LongDocURL, judged"], [
 ["Accuracy, one look / again", *(f"{pc(k['accuracy']['first'][0])} / {pc(k['accuracy']['final'][0])}" for k in (MM, LD, LJ))],
 ["Gain in accuracy", *(ci(rc(k)['accuracy_gain']) for k in SETS)],
 ["Gain in right real answers", *(ci(rc(k)['real_answer_gain']) for k in SETS)],
 ["Certified yield, one look / again", *(f"{pc(rc(k)['yield_first'][0])} / {pc(rc(k)['yield_final'][0])}" for k in SETS)],
 ["Gain in certified yield", *(ci(rc(k)['yield_gain']) for k in SETS)],
 ["The same, risk matched per question", *(ci(rc(k, w='question')['yield_gain']) for k in SETS)],
 ["Yield gain minus real-answer gain", *(ci(rc(k)['yield_minus_real_answer_gain']) for k in SETS)],
 ["Share of right real answers shown, one look / again", *(f"{pc(sh(k)['first'][0])} / {pc(sh(k)['final'][0])}" for k in SETS)],
 ["Change in that share", *(ci(sh(k)['gain']) for k in SETS)],
 ["Coverage, one look / again", *(f"{pc(ce(k)['coverage_first'])} / {pc(ce(k)['coverage_final'])}" for k in (MM, LD, LJ))],
 ["Measured document risk, one look / again", *(f"{ce(k)['doc_risk_first']:.3f} / {ce(k)['doc_risk_final']:.3f}" for k in (MM, LD, LJ))]],
 "<b>Table 1.</b> One look against several at a 10% risk limit. Gains are in percentage points with 95% intervals.")}
<p>Looking again adds right real answers on both benchmarks and under both label sets. We detect no gain in certified yield at a 10% limit, with either way of weighting risk. This does not show that the gain is zero: the intervals allow a rise of 2 to 5 points. Yield falls short of the gain in right answers in every column. That by itself is weak evidence, because
yield is a part of accuracy and a smaller gain is expected. The share of right answers that can be shown is the fairer measure. It falls in all three columns, and each interval includes zero.</p>
{table(["Limit α", "MMLongBench-Doc", "LongDocURL", "LongDocURL, judged"], [[a, *(ci(rc(k, b)['yield_gain']) for k in SETS)] for a, b in (("5%", "0.05"), ("10%", "0.1"), ("15%", "0.15"), ("20%", "0.2"))],
 "<b>Table 2.</b> Gain in certified yield from looking again, percentage points with 95% intervals, not corrected for multiple comparisons.")}
<p>Table 2 shows other limits. With judged labels looking again adds yield at a 20% limit. An earlier gain at 5%, seen when only 627 questions had judged labels, is no longer clear with all of them. So extra looks can pay, more so at loose limits. The accuracy gain does not tell you whether they do.</p>
<p><b>How firm is this?</b> The central quantity, yield gain minus half of the accuracy gain at 10%, is {ci(YL['yield_gain_minus_half_accuracy_gain'])} with rule labels and {ci(YJ['yield_gain_minus_half_accuracy_gain'])} with judged labels. The second interval includes zero. The gap between accuracy and yield therefore depends in part on how answers are marked.</p>
<h3>5.2 Refusals become attempts, and most attempts are wrong</h3>
{table(["First look → last look", "MMLongBench-Doc", "right before → after", "LongDocURL", "right before → after", "judged", "right before → after"],
 [[n, *(x for k in SETS for x in (k['transitions'][t]['n'], f"{k['transitions'][t]['right_before']} → {k['transitions'][t]['right_after']}"))] for n, t in (
  ("refusal → answer", "refusal_to_answer"), ("answer → answer", "answer_to_answer"), ("answer → refusal", "answer_to_refusal"), ("refusal → refusal", "refusal_to_refusal"))],
 "<b>Table 3.</b> What looking again does to each question. “Right” includes correct refusals.")}
<p>On LongDocURL the rate of refusals falls from {pc(YL['refusals'][0],0)} to {pc(YL['refusals'][1],0)}. The {T2['refusal_to_answer']['n']} questions concerned gain {T2['refusal_to_answer']['right_after'] - T2['refusal_to_answer']['right_before']} right answers and add {T2['refusal_to_answer']['n'] - T2['refusal_to_answer']['right_after']} wrong ones. Questions that already had an answer change a lot but gain nothing on balance: {YL['flips_among_answered_twice']['wrong_to_right']} went from wrong to right and {YL['flips_among_answered_twice']['right_to_wrong']} from right to wrong. If only the refusals that became answers are
allowed to change, accuracy rises by {ci(YL['parts']['only_refusals_that_became_answers']['accuracy_gain'])} points and yield by {ci(YL['parts']['only_refusals_that_became_answers']['yield_gain'])}. If only the other questions may change, the figures are {ci(YL['parts']['everything_else']['accuracy_gain'])} and {ci(YL['parts']['everything_else']['yield_gain'])}. On MMLongBench-Doc the same shift takes correct refusals away, which hides {100*rc(YM)['real_answer_gain'][0]:.1f} points of new right answers behind an unchanged accuracy.</p>
<p><b>Dilution can account for the lower share.</b> With a fixed budget of wrong answers, more attempts force a higher threshold even if scores stay as good as before. To see how much this explains, we leave every first-look answer as it was and give each new attempt the score and correctness of a randomly drawn
first-look attempt. The share of right answers shown would then fall from {pc(sh(YL)['first'][0])} to {pc(YL['dilution_share'][0])} on LongDocURL, from {pc(sh(YJ)['first'][0])} to {pc(YJ['dilution_share'][0])} with judged labels and from {pc(sh(YM)['first'][0])} to {pc(YM['dilution_share'][0])} on MMLongBench-Doc. We observe {pc(sh(YL)['final'][0])}, {pc(sh(YJ)['final'][0])} and {pc(sh(YM)['final'][0])}. The redraws alone spread these values by about 4 to 6 points either way, and the observed shares are uncertain too. So the fall needs no loss of score quality to explain it, but we cannot rule out some.</p>
<p><b>Gained and given back.</b> With the identity of Section 3, on LongDocURL the old threshold would gain {ci(xL['right_gained_at_old_threshold'])} points of right answers and {ci(xL['wrong_gained_at_old_threshold'])} of wrong ones. Restoring the limit gives back {ci(xL['right_given_back_to_restore_the_limit'])}. The new answers have odds of {xL['odds_of_new_answers_right_per_wrong']:.2f} right per wrong, against a price of {xL['price_right_per_wrong']:.2f}.
They barely pay for themselves. With judged labels the odds are {xJ['odds_of_new_answers_right_per_wrong']:.2f} against a price of {xJ['price_right_per_wrong']:.2f}, so there they pay a little. This split uses one threshold per arm set on all documents, so its net differs slightly from Table 1.</p>
<h3>5.3 High scores that arrive late</h3>
{fig("score_v3", "<b>Figure 2.</b> Accuracy of high-scoring answers, by when the score was reached. The loop stops at 0.9.")}
<p>Answers that score at least 0.9 only after looking again are right less often than answers that do so at once. The difference is {ci(MM['high_score']['difference'])} points on MMLongBench-Doc and {ci(LD['high_score']['difference'])} on LongDocURL. With judged labels it is {ci(LJ['high_score']['difference'])}, which also excludes zero, by less.
Late questions are by design those that failed the first check, so they are harder, and stopping at the first high score also favours drafts on which the verifier erred upwards. Our data cannot separate the two.</p>
{table(["Late answers scoring at least 0.9", "MMLongBench-Doc", "LongDocURL", "LongDocURL, judged"], [[n, *(f"{100*k['late_high_score'][t]['right']:.0f}% of {k['late_high_score'][t]['n']}" for k in SETS)] for n, t in (
  ("same answer as at first", "same_answer"), ("replaced a refusal", "was_a_refusal"), ("replaced a different answer", "answer_replaced"))],
 "<b>Table 4.</b> Share right among late high scores, by what the answer replaced. Small groups.")}
<p>The low accuracy sits mostly in one group: answers that replaced a different answer. This suggests a rule that costs no model calls: <i>an answer that replaced a different answer keeps the lower of its two scores</i>. The rule reads only the run itself, so Proposition 1 still applies. On these logs it changes yield at a 10% limit
by {ci(YM['discount']['document|0.1']['gain_over_last_look'])}, {ci(YL['discount']['document|0.1']['gain_over_last_look'])} and {ci(YJ['discount']['document|0.1']['gain_over_last_look'])} points in the order of Table 4. We found it by trying four such rules on these same logs, so the numbers are optimistic. It is a hypothesis for the unseen documents, not a result.</p>
<h3>5.4 Where the coverage goes</h3>
{fig("budget", "<b>Figure 3.</b> All questions at a 10% limit. Orange could be recovered by a perfect score, violet by unlimited calibration data, grey only by better drafts (or, for correct refusals, by a verifier that can score them).")}
<p>“Not answerable” drafts never score high enough to be shown at this limit, so the ceiling that applies to this verifier counts real answers only: {pc(bm['ceiling_real_answers'])} on MMLongBench-Doc and {pc(bl['ceiling_real_answers'])} on LongDocURL. A verifier that could also vouch for correct refusals would have a ceiling of {pc(bm['ceiling_any_draft'])} on MMLongBench-Doc. With last drafts only, {pc(bm['lost_to_reader_and_retrieval'],0)} of its questions are out of reach if refusals earn no credit and {pc(1-bm['ceiling_any_draft'],0)} if they do. The two benchmarks fail differently. On MMLongBench-Doc a perfect
verifier would add {100*bm['lost_to_ranking']:.1f} points and the rest needs better drafts. On LongDocURL the score itself loses {100*bl['lost_to_ranking']:.1f} points. Reaching 40% coverage at this limit needs at least 30% of all questions to get a right, real answer, even with a perfect verifier. MMLongBench-Doc is at {pc(CM['real_and_correct'],0)}.</p>
<p>Of the {er['n_wrong']} wrong final drafts on answerable MMLongBench-Doc questions, {pc(er['no_evidence_page_and_refused'],0)} are refusals and {pc(er['no_evidence_page_and_wrong_answer'],0)} wrong answers with no evidence page retrieved, {pc(er['evidence_page_seen_but_refused'],0)} are refusals although an evidence page was retrieved, and {pc(er['evidence_page_seen_wrong_answer'],0)} are wrong answers with
an evidence page retrieved.</p>
{fig("ends", "<b>Figure 4.</b> Where answerable questions end. A fetched page may still be misread, or read and misused; the logs cannot separate the two.")}
<p><b>Which step fails most.</b> On LongDocURL page search is nearly solved ({pc(sL['page_fetched'],0)} of answerable questions have an evidence page fetched) and wrong answers with the page at hand dominate. If every question had its page and the reader kept its present skill, accuracy would rise by about {100*sL['perfect_search_adds_at_most_about']:.0f} points. Reading every fetched page perfectly would add {100*sL['perfect_reading_of_fetched_pages_adds']:.0f}.
On MMLongBench-Doc the same figures are {100*sM['perfect_search_adds_at_most_about']:.0f} and {100*sM['perfect_reading_of_fetched_pages_adds']:.0f}. List questions are the worst case: {liL[0]} of {liL[1]} on LongDocURL end in a wrong answer although a page was fetched. These are rough bounds, since questions with a missed page may also be harder to read.</p>
<h3>5.5 PDFs that text search cannot see</h3>
{fig("search", "<b>Figure 5.</b> Page search on MMLongBench-Doc, with bge-small in place of bge-m3 in all arms.")}
<p>{S['pages_without_text']:,} of {S['pages']:,} MMLongBench-Doc pages have fewer than 50 characters in their text layer, and in 29 PDFs almost every page does. Our runs read the text layer only, so for those PDFs keyword and embedding search ranked empty strings. In the logged runs an evidence page was among the first four for {pc(lp['first_four'])} of their {lp['n']} answerable questions.</p>
<p>We repeated the search on a CPU with bge-small in place of bge-m3, once as before and once with OCR on exactly those pages. An evidence page is now in the top four for {pc(ho['hit@4'][0])} of all answerable questions against {pc(hy['hit@4'][0])} without OCR, a gain of {ci(S['paired']['hybrid|ocr minus hybrid|text']['all'])} points, and for {pc(ho['hit@4 blind'][0])} against {pc(hy['hit@4 blind'][0])} in the affected PDFs. A small
cross-encoder that reorders the top ten adds {ci(S['paired']['rerank|ocr minus hybrid|ocr']['all'])}. This is page search only, scored with the benchmark&#8217;s own page labels, some of which are known to be wrong [24]. That OCR matters for text search is not new [23, 24]. What we add is the count for this benchmark: a pipeline that reads
only the text layer is blind on a fifth of its PDFs, and a comparison with visual search on it should say whether the text arm used OCR.</p>
<p><b>Answers with OCR (H3).</b> We then ran the full system with OCR on all {OB['all']['looking_again']['n']} questions of these PDFs, with the frozen analysis script. H3 is <b>not supported</b>: accuracy goes from {pc(OB['all']['looking_again']['without'])} to {pc(OB['all']['looking_again']['with'])}, {ci(h3)} points, although an evidence page is found for {100*H3['page_hit_gain']['point']:.1f} points more of the answerable questions. We therefore claim
no accuracy benefit. A breakdown chosen after seeing this result suggests why. On the {OB['answerable']['looking_again']['n']} answerable questions accuracy goes from {pc(OB['answerable']['looking_again']['without'])} to {pc(OB['answerable']['looking_again']['with'])} ({ci(OB['answerable']['looking_again']['gain'])}). On the {OB['unanswerable']['looking_again']['n']} unanswerable ones it goes from {pc(OB['unanswerable']['looking_again']['without'])} to {pc(OB['unanswerable']['looking_again']['with'])} ({ci(OB['unanswerable']['looking_again']['gain'])}), because the
system no longer refuses almost everything. With OCR, looking again changes accuracy by {ci(OB['looking_again_inside_ocr_arm']['gain'])}. This is the pattern of Section 5.2 again: more evidence turns refusals into attempts, and correct refusals are lost with the wrong ones. The two arms ran in different weeks and the older one stored no library versions, so part of the difference may come from there.</p>
<h3>5.6 The same looks, used in other ways</h3>
{fig("uses", "<b>Figure 6.</b> Uses of the same logged looks under both label sets, each with its own calibrated threshold. One look is the zero line.")}
{table(["Rule, α = 0.10", "extra looks", "LDU accuracy", "LDU yield", "yield minus one look", "MMLB accuracy", "MMLB yield", "yield minus one look"],
 [[n, f"{100*bL[k]['extra_looks']:.0f}%", pc(bL[k]['accuracy']), pc(bL[k]['yield']), ci(bL[k]['yield_minus_one_look']), pc(bM[k]['accuracy']), pc(bM[k]['yield']), ci(bM[k]['yield_minus_one_look'])] for n, k in (
  ("One look", ONE), ("New answer, always (the loop)", ALW), ("Keep the higher-scored answer", "keep the higher-scored of the two answers"), ("New answer on low scores", LOW), ("New answer after a refusal", REF), ("New answer, trained trigger", TRIG), ("Check: show only if unchanged", AGREE))],
 "<b>Table 5.</b> Our versions of published ideas on our own records, not runs of the authors’ systems. Targeting low scores follows the idea of [1], the trained trigger that of [27, 28]. Share of extra looks is for LongDocURL.")}
<p><b>As a check.</b> On LongDocURL, showing the last answer only if it equals the first gives the highest yield of the six rules. It gains at 5, 15 and 20% too. With judged labels the gain at 10% is larger, {ci(bJ[AGREE]['yield_minus_one_look'])} points, and it holds at 5 and 15% but not clearly at 20%. The questions where the answer changed keep their new answer as an unconfirmed draft, so accuracy is that of the loop. The reason is visible in the records. Among LongDocURL questions that got more looks, an answer that stayed the same is right in {pc(gL['same answer after more looks']['right_last'][0],0)} of {gL['same answer after more looks']['questions']} cases, about as often as one that passed at the first look ({pc(gL['stopped at the first look']['right_last'][0],0)}). An answer that changed is right in {pc(gL['another answer after more looks']['right_last'][0],0)} of {gL['another answer after more looks']['questions']}, before and after the change alike.
The verifier hardly sees this difference: the median first scores of the two groups are {gL['same answer after more looks']['median_first_score']:.2f} and {gL['another answer after more looks']['median_first_score']:.2f}. On MMLongBench-Doc the gap is smaller ({pc(gM['same answer after more looks']['right_last'][0],0)} against {pc(gM['another answer after more looks']['right_last'][0],0)}) and yield does not move.</p>
<p><b>How much of this is luck?</b> The best of six rules (the trained trigger was added later) will look better than it is. If we pick the best rule on half of the documents and measure it on the other half, the gain over one look is {100*bL['honest_choice']['yield_gain_on_the_other_half']:+.1f} points on LongDocURL (this rule is picked in {bL['honest_choice']['times_chosen'][4]} of 60 splits), {100*bJ['honest_choice']['yield_gain_on_the_other_half']:+.1f} with judged labels, and {100*bM['honest_choice']['yield_gain_on_the_other_half']:.1f} on MMLongBench-Doc. The idea itself came from the same logs, so even this is not a confirmation.</p>
<p><b>After a refusal.</b> Looking again only when the first draft is a refusal keeps the accuracy of the full loop with {100*bL[REF]['extra_looks']:.0f}% of the extra looks on LongDocURL and {100*bM[REF]['extra_looks']:.0f}% on MMLongBench-Doc. Spending the same number of looks on the lowest scores is worse for accuracy ({pc(bL[LOW]['accuracy'])} against {pc(bL[REF]['accuracy'])} on LongDocURL). A question with a right answer can only lose from another look, and the
score does not find the wrong answers that another look would fix. A trained trigger does not beat it. We fitted a small model on other documents to predict from the first look how much another look helps, in the spirit of [27, 28], and gave it the same number of looks. On LongDocURL it makes the same choice as the refusal rule for {pc(bL['trained_trigger_agrees_with_refusal_rule'],0)} of questions and reaches
{pc(bL[TRIG]['accuracy'])}. On MMLongBench-Doc it chooses differently and gains nothing ({pc(bM[TRIG]['accuracy'])}). The published critics use larger models and more training data, so this is a weak form of them.</p>
<h3>5.7 Two things that did not work</h3>
<p><b>A learned acceptance score.</b> A logistic model on ten observable features (both scores, agreement between drafts, refusals, answer shape), fitted on separate documents, raises LongDocURL yield by {ci(P('LongDocURL','learned_score-minus-last_look','correct_answered'))} points under rule-based labels. Under judged labels, on the
627 questions that had them at the time, the gain is {ci(lg['judged_labels'])}, while rule-based labels on the same questions still show {ci(lg['rule_labels'])}. The model had learned which answer formats the matcher accepts. On MMLongBench-Doc it loses {ci(P('MMLongBench-Doc','learned_score-minus-last_look','correct_answered'))}, because it uses up calibration documents.</p>
<p><b>Stopping at the calibrated threshold.</b> Proposition 1 lets the system stop as soon as a score passes λ̂. On MMLongBench-Doc this saves {-P('MMLongBench-Doc','stop_early_envelope-minus-last_look','looks')[0]:.2f} looks per question at α = 0.10 and {-P('MMLongBench-Doc','stop_early_envelope-minus-last_look','looks','0.2')[0]:.2f} at α = 0.20, with no detectable change in yield. The loop already stops at 0.9, which is close to λ̂. These logs keep only the first and last look, so a rule that uses all four is untested.</p>
{SECOND_TEXT}
<h3>5.9 What if the limit applied to shown answers?</h3>
<p>Our limit counts wrong answers over all questions. A person reading one answer cares about a different number: the share of shown answers that are wrong, as in selective question answering [33]. At the 10% limit that share is {pc(sw('LongDocURL','one look'),0)} for one look on LongDocURL and {pc(sw('MMLongBench-Doc','one look'),0)} on MMLongBench-Doc. <b>A 10% limit in our sense does not make a shown answer trustworthy.</b></p>
{table(["Wrong among shown, target", "one look", "last look minus one look", "check minus one look"], shown_rows, f"<b>Table {8 if G else 6}.</b> Right answers shown, as a share of all questions, when the threshold aims at a share of shown answers that are wrong. The threshold is set on half of the documents and measured on the other half. It carries no guarantee, and the measured share runs a few points above the low targets. Exploratory.")}
<p>With a target of 10%, neither system can show more than about 1% of questions. No re-use of the looks changes that. At 30% on LongDocURL the check shows more right answers than one look under both label sets. At 40 and 50%, with judged labels, simply taking the new answer also helps. So our finding of no detectable gain from new answers is about strict limits, and should not be read as general.</p>

<h3>5.10 Supporting checks</h3>
{table(["Rule, α = 0.10", "MMLB risk", "coverage", "right if shown", "LDU risk", "coverage", "right if shown"],
 [[n, *(x for k in ("MMLongBench-Doc", "LongDocURL") for x in (f"{R(k, r)['doc_risk']:.3f}", pc(R(k, r)['coverage']), pc(R(k, r)['selective_accuracy'])))] for n, r in (
  ("One look", "first_look_only"), ("Looking again", "last_look"), ("Stop early (Prop. 1)", "stop_early_envelope"), ("Question-weighted (Prop. 2)", "stop_early_pooled"), ("First-look threshold reused", "first_look_threshold_reused"))],
 f"<b>Table {9 if G else 7}.</b> Validity over 200 splits. The last row applies a threshold to scores it was not calibrated on. It breaks the limit, as [1] found for images. Prop. 2 uses caps of 20 and 40 questions per document.")}
<p><b>Planted instructions.</b> In {inj['pairs']} paired tests on benchmark pages with a planted instruction, a guard that paints over the instruction, next to data markers in the style of [20], cut hijacked first drafts from {inj['first_draft_hijacked'][0]} to {inj['first_draft_hijacked'][1]} (exact McNemar p = {inj['p_first_draft']:.4f}). No final answer was hijacked in either arm, and accuracy on
attacked pages was {inj['right'][1]} of {inj['pairs']} with the guard and {inj['right'][0]} without (p = {inj['p_right']:.2f}). The attacks were fixed strings that did not adapt to the guard, and its prompt and cut-off were tuned on 60 page pairs that overlap with these questions. We therefore make no claim about protecting final answers. The guard was on during the benchmark runs and removed evidence on {pc(K['guard_blocked_evidence_mmlb'],0)} of MMLongBench-Doc questions, none of which contain a planted instruction.</p>

<h2>6. Limitations</h2>
<p><b>Exploratory data.</b> No result here has been confirmed on unseen documents, and the second system supported none of its four tests. H3 was specified in advance, but its documents had been seen before. <b>Two weak systems.</b> The main results use one reader, one verifier and one tool order; the second system is small too and searches by keyword only. Accuracy is far below current systems, and a stronger verifier could
turn extra looks into yield. <b>No redraft control</b> in the main system: we cannot say there how much is due to new evidence and how much to a second attempt. <b>One stopping level.</b> The loop stops at 0.9. On LongDocURL most first-look answers that are shown stopped there at once and are identical in both arms. <b>Labels.</b> The rule-based LongDocURL labels are noisy, the judged labels come from a language model, and no person has checked either. A 2026 revision of MMLongBench-Doc corrected 106 annotations, among them 64 reference answers [32]; we have not rescored with it. A blinded package for two human annotators is ready but not yet used. <b>First and last look only.</b> Which tool causes the effect is unknown. <b>Refusals.</b> The
verifier cannot score “Not answerable” drafts, so the system never earns credit for recognising an unanswerable question. <b>Scope.</b> English PDFs from two benchmarks. The guarantee does not carry over to other document types.</p>

<h2>7. Confirmatory protocol</h2>
<p>The repository fixes, before any run, the 236 LongDocURL PDFs that were never used (1,287 questions), the label rule, seeds and analysis scripts. The first version named H1 (a score of at least 0.9 is worth less when reached only after looking again), H2 (yield gains less than accuracy) and H3 (OCR raises accuracy on the 29 PDFs without text).
Before any run we added, with dates: H2b, that less than half of the accuracy gain becomes yield, because H2 is likely to hold whenever accuracy rises; H4, that the rule of Section 5.3 raises yield; and H5, that questions answered at both looks do not change by more than 3 points on balance. The title rests on H2b. If it fails, the title changes. On the present 160 documents the quantity in H2b is {ci(YL['yield_gain_minus_half_accuracy_gain'])} points, and {ci(YJ['yield_gain_minus_half_accuracy_gain'])} with judged labels. H4 is borderline with rule labels. Either outcome is possible. The margin in H5 and the plan to test H2b on its own at 5%, with a Holm correction only over H4 and H5, were set after a dry run of these tests on the same 160 documents. We will also report the correction over all three. H3 has been run and is not supported (Section 5.5). A second protocol (docs/PROTOCOL_2.md), fixed before the last third of the run, adds R1 (looking again only after a refusal loses less than 2 points of accuracy with under 60% of the extra looks), R2 (it beats the same looks spent on low scores) and R3 (the second look as a check raises yield over one look).
Before it was written, the run script had printed the overall accuracy of one of the three parts, which we saw. No yield or per-question outcome was seen. H1, H2 and the added tests are still open; one of three parts, about 5 GPU hours, is missing.</p>

<h2>8. Ethics and reproducibility</h2>
<p>The benchmarks are public and no personal data was collected. Planted instructions are harmless strings on local copies. A user who reads “10% risk” as “90% right” would be misled, so the demo states the difference next to every limit. Code, logs,
protocol and the scripts that produce the reported results are at github.com/sachin-44/sage-doc. Compute was free Kaggle GPUs and a CPU. AI assistance (Claude) was used for code, analysis and drafting.</p>

<h2>9. Conclusion</h2>
<p>In this system, the net gain from looking again came from refusals that became attempts. That raises the number of right drafts, but most of the new attempts are wrong, so under a risk limit the system had no detectable gain in what it could show. The same looks did more when they were used to confirm the first answer. A second system did not confirm this, with intervals too wide to rule it out. If it holds in the unseen run of the first system, the advice is simple: take new answers after a refusal to raise accuracy, and require agreement before an answer is shown as safe. Whoever adds a tool to an agent that may abstain should report the gain at equal certified risk, and how much of the accuracy gain comes from
questions the agent used to refuse.</p>

<h2>Appendix: proofs</h2>
<p><b>Proposition 1.</b> Each ℓ<sub>i</sub> is non-increasing in λ, lies in [0, 1] and is 0 at λ = +∞. Let λ* be the smallest λ in Λ with Σ<sub>i≤n+1</sub> ℓ<sub>i</sub>(λ)/(<i>n</i> + 1) ≤ α. It exists because of +∞. Since ℓ<sub>n+1</sub> ≤ 1, any λ that passes the test for λ̂ also passes the test for λ*, so λ̂ ≥ λ*
and ℓ<sub>n+1</sub>(λ̂) ≤ ℓ<sub>n+1</sub>(λ*). λ* is a symmetric function of the <i>n</i> + 1 documents. By exchangeability, given the unordered set of documents, ℓ<sub>n+1</sub>(λ*) has mean Σ<sub>i≤n+1</sub> ℓ<sub>i</sub>(λ*)/(<i>n</i> + 1) ≤ α. A rule that shows only drafts with score at least λ̂ has, for each question, an error
no larger than max<sub>t</sub> 1[<i>S<sub>ijt</sub></i> ≥ λ̂] <i>W<sub>ijt</sub></i>. Averaging over questions gives the claim. ∎</p>
<p><b>Proposition 2.</b> <i>Z<sub>i</sub></i> is non-increasing, at most (1 − α)<i>m</i><sub>max</sub>, and equals −α<i>m<sub>i</sub></i> ≤ 0 at λ = +∞. The same argument with target 0 and bound (1 − α)<i>m</i><sub>max</sub> gives E[<i>Z</i><sub>n+1</sub>(λ̂)] ≤ 0, which is the claim. ∎</p>
<p><b>Proposition 3.</b> P(<i>A</i>) = P(<i>A</i> and right) + P(<i>A</i> and wrong) ≤ <i>a</i> + α. For a rule that always shows the last draft, <i>a</i> is its accuracy. A rule that may pick among looks can reach the share of questions with any right look, {pc(CM['either_look_correct'])} and {pc(CL['either_look_correct'])} for our first and last looks. ∎</p>
<p><b>Why the split half matters.</b> The bound needs 1/(<i>n</i> + 1) ≤ α, so nothing can be shown at α = 2% with fewer than 49 calibration documents. Proposition 2 pays (1 − α)<i>m</i><sub>max</sub> instead of 1, which is why it is far more cautious in Table {8 if G else 6}.</p>

<h2>References</h2><ol class="refs">{"".join(f"<li>{html.escape(r)}</li>" for r in refs)}</ol>
"""
CSS = """@page{size:A4;margin:17mm 20mm 16mm}body{font:10.4pt/1.42 "Liberation Serif",serif;color:#111;margin:0}h1{font-size:18pt;line-height:1.2;text-align:center;margin:0 6mm 8px}
.by{text-align:center;color:#444;margin:0 0 12px}h2{font-size:12.6pt;margin:15px 0 5px;break-after:avoid}h3{font-size:10.8pt;margin:11px 0 4px;break-after:avoid}p{margin:0 0 7px;text-align:justify;hyphens:auto}ol{margin:0 0 8px;padding-left:20px}li{margin-bottom:3px}
.abs{margin:0 8mm 10px;font-size:9.8pt;text-align:justify}.prop{border-left:2.5px solid #257de0;padding:4px 0 4px 10px;margin:0 0 8px;break-inside:avoid}figure{margin:9px 0 10px;text-align:center;break-inside:avoid}figure img{width:92%}figcaption,caption{font-size:9pt;text-align:left;line-height:1.3;margin-top:3px}
caption{caption-side:top;margin-bottom:5px}table{border-collapse:collapse;width:100%;font-size:8.9pt;margin:8px 0 11px;break-inside:avoid;border-top:1.2px solid #111;border-bottom:1.2px solid #111}th{border-bottom:.7px solid #111;font-weight:bold}th,td{text-align:left;padding:2.6px 8px 2.6px 0;vertical-align:top}.refs{font-size:8.9pt;line-height:1.3}"""
page = ROOT / "paper/paper_v3.html"
page.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Accuracy Is Not Yield</title><style>{CSS}</style><body>{body}</body></html>', encoding="utf-8")
out = ROOT / "paper/SAGE-Doc_research_v3.pdf"
chrome = next((c for c in ("/opt/pw-browsers/chromium", shutil.which("chromium"), shutil.which("google-chrome")) if c and Path(c).exists()), None)
if not chrome:
    sys.exit(f"wrote {page}; print it to PDF from any browser")
subprocess.run([chrome, "--headless", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True)
print(out)
