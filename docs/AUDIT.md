# Research audit, 23 December 2026

Written as a demanding reviewer would. Scores are out of 10, for the project **as it stood before this pass**.

| Dimension | Score | Why |
|---|---|---|
| Research significance | 7 | Knowing when a document assistant is wrong matters. |
| Scientific novelty | 3 | "Calibrate after the loop" is in BCEA; whole runs, documents as units and any-stopping validity all appear in 2026 papers. See `LITERATURE_MATRIX.md`. |
| Mathematical contribution | 2 | A correct use of conformal risk control. No new theorem, and none should be claimed. |
| Algorithmic contribution | 3 | A fixed three-step loop. |
| Technical sophistication | 6 | Two vision-language models, hybrid search, guard and calibration work together on free GPUs. |
| Experimental design | 5 | Two benchmarks, but every result comes from data that was read during development. |
| Statistical validity | 6 | Splits and bootstrap are by document. The question-weighted guarantee was never stated separately. |
| Dataset quality | 6 | Good benchmarks. LongDocURL labels are rule-based and disagree with judged labels on 12% of the questions scored both ways (78 of 627). |
| Baseline strength | 3 | No published system is run. Accuracy of 0.305 compares with 0.51 to 0.63 in recent work. |
| Generalisation | 4 | One reader, one verifier. |
| Adversarial robustness | 3 | Weak attacks; final answers were never hijacked even without the guard. |
| Computational efficiency | 3 | 3.6 and 3.1 looks per question on average, with no gain in certified answers. |
| Reproducibility | 7 | Public code and logs, seeded. No exact model revisions, no locked dependencies. |
| Real-world usefulness | 3 | Answers 18 to 22% of questions, and 46 to 38% of those answers are wrong. |
| Demonstration quality | 4 | Works, but shows little of the evidence. |
| Manuscript quality | 5 | Clear and candid, with the wrong headline claim. |
| Publication readiness | 3 | A workshop paper after the confirmatory run; not ready for a main conference. |

## Fatal or near-fatal problems

1. **The headline claim is not new.** Six 2026 papers cover its parts. *Fix:* change the claim to the matched
   comparison of one look and several looks at equal certified risk. *Cost:* none. *Check:* the literature matrix.
2. **The comparison it was built on is a straw man.** A threshold from one score distribution, applied to another,
   fails by construction. *Fix:* keep it as a sanity check, not a result. *Cost:* none.
3. **Page search is blind on 29 of 135 MMLongBench-Doc PDFs.** They have no text layer, OCR was off, and an evidence page
   was found for 20% of their answerable questions against 72% for PDFs with text. This affects 262 of 1,091 questions.
   *Fix:* OCR on such pages (done, tested). *Cost:* CPU only, plus 3.5 GPU hours to measure accuracy.
   *Check:* hypothesis H3 in the protocol. Run on 24 December: not supported (+4.2 points [−1.5, +10.4]).
4. **All results are exploratory.** *Fix:* a frozen protocol and 236 LongDocURL PDFs that were never run.
   *Cost:* 18.5 GPU hours. *Check:* hypotheses H1 and H2.
5. **The reader is weak.** At α = 0.10, 74% of all MMLongBench-Doc questions are out of reach of any threshold on this verifier's
   scores. A verifier that could vouch for correct refusals would leave 59% out of reach. *Fix:* OCR, better page search, a stronger reader. *Cost:* GPU.

## Misleading or unsupported statements found

- "Coverage" counted "Not answerable" drafts as possible answers. None is ever accepted at these settings, so the
  real ceiling on MMLongBench-Doc is 26% at α = 0.10, not 40%.
- "Adaptive evidence acquisition improved LongDocURL accuracy by 5.3 points" is true, but the number of right answers the
  system may give at α = 0.10 did not rise (−0.7 points, 95% interval −3.5 to +2.3).
- "Injection defence reduced hijacked first drafts from 14 to 0" is true for first drafts only. No final answer was
  hijacked in either arm, and accuracy on attacked pages was lower with the guard (27 against 34 of 119, p = 0.09).
  It is a supporting experiment, not a contribution.
- The README's offline demo figures (16.7% to 80.8%) come from a simulator. They are labelled, but they are the first
  numbers a visitor sees.
- 200 random splits reuse the same documents. They average out the split, they are not 200 experiments.

## Data leakage and contamination

- Calibration and test documents never overlap within a split. The stop score and tool order used no labels.
- The injection strip prompt and its threshold were chosen on the same 60 page pairs they are scored on.
- A learned acceptance score looked like a clear gain on LongDocURL (+4.9 points of right answers, 95% interval +2.7 to
  +7.1). With judged labels on the 627 questions that have them the gain is **zero** (−3.3 to +3.0), while rule-based labels
  on the same questions still show +3.3. The score had learned the matcher's habits, not correctness. It is
  reported as a negative result.

## Components that add cost without measured value

| Component | Evidence | Decision |
|---|---|---|
| Look-again loop | +5.3 accuracy points on LongDocURL, none on MMLongBench-Doc, no gain in certified answers on either | keep as the object of study, not as a selling point |
| Learned acceptance score | gain vanishes with better labels | not used |
| Injection guard on clean data | blocked evidence on 10% of MMLongBench-Doc questions that contain no attack | keep switchable, report the cost |
| Stopping early at the calibrated threshold | saves 0.02 looks at α = 0.10 and 0.26 at α = 0.20 on MMLongBench-Doc | valid but small; keep the calibrator, no headline |
