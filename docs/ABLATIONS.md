# Ablations

All numbers come from the logs and are exploratory, except the OCR accuracy row, which was specified in advance (H3). Yield is the share of all questions that get a right answer at a certified
10% risk. Changes are percentage points with 95% document-bootstrap intervals.

| Change | MMLongBench-Doc | LongDocURL | Cost | Keep? |
|---|---|---|---|---|
| Look again up to three times, effect on accuracy | −0.2 [−2.3, +1.9] | +5.3 [+2.5, +8.0] | 2.6 and 2.1 more looks per question | object of study |
| The same, effect on yield | +0.8 [−0.7, +2.0] | −0.7 [−3.5, +2.3] | as above | object of study |
| Learned acceptance score, effect on yield | −1.1 [−1.6, −0.5] | +4.9 [+2.7, +7.1] on rule labels, 0.0 [−3.3, +3.0] on judged labels | calibration documents | no |
| Only refusals that became answers may change, yield | +0.5 [−0.5, +1.6] | +0.1 [−1.9, +2.5] | none | explains the main result |
| Replaced answers keep the lower of two scores, yield | +0.1 [−0.6, +1.2] | +2.4 [+0.3, +5.5]; judged +1.9 [−0.5, +6.4] | none | candidate, picked on these logs, to be tested (H4) |
| Stop at the calibrated threshold | saves 0.02 looks | see `coverage_study.json` | none | optional |
| Question-weighted instead of document-weighted guarantee, coverage | 15.0% instead of 17.9% | 9.6% instead of 22.5% | coverage | when the question count matters |
| OCR on pages without text, effect on page search | +55 points on 188 questions in 29 PDFs without text (11% to 66%); +13 over all; `page_search.json` | not measured | about 5 CPU minutes for 1,741 pages | yes |
| The same, effect on accuracy in those 29 PDFs (262 questions) | +4.2 [−1.5, +10.4], H3 not supported; answerable +15.8 [+9.6, +22.6], unanswerable −26.4 [−38.5, −14.1] | not measured | a few GPU hours | yes, for page search only; no accuracy benefit is claimed |
| Remove planted instructions, hijacked first drafts | 14 to 0 of 119 | not tested | removes evidence on 10% of clean questions | optional |

Not available from the logs, because only the first and last look were stored: each tool's step, two looks instead of four, claim
splitting against whole-answer scoring, and visual retrieval. New runs store every look, so the confirmatory run will show the added
effect of each step in its fixed order (zoom, then switch, then fetch). It cannot show a tool on its own; that needs separate runs.
