# Statistics audit

25 December 2026. Old logs only. Numbers: `results/statistics_audit.json`, made by `scripts/statistics_audit.py`. The 10% limit stays primary.

| Question | Finding | Consequence |
|---|---|---|
| **Pairing.** Are the same questions compared? | Yes. First and last look come from one record. The OCR test pairs by question id. | Paired differences are right. |
| **Clustering.** Do questions of one document move together? | Design effect 1.26 for accuracy and 1.30 for the accuracy gain on LongDocURL; 0.95 and 1.16 on MMLongBench-Doc. | Intervals that ignore documents would be about 14% too narrow on LongDocURL. All ours resample documents. |
| **Threshold picked and tested on the same data?** | The paper picks it on half of the documents and reads yield on the other half, 400 times. Picking on all data would give almost the same yield (15.4 against 15.3% on LongDocURL). | No visible optimism. The score has one threshold and no trained part. |
| **Does the limit hold on held-out documents?** | Average share of wrong answers shown is 9.9% (LongDocURL) and 10.1% (MMLongBench-Doc) with the plain threshold used here. The paper's rule adds the finite-sample term. | This plain version is for diagnosis only. The guarantee holds on average over draws of documents, not for one given set. |
| **Leakage.** | Splits are by document. The score was chosen on MMLongBench-Doc and earlier LongDocURL logs, so all old numbers are exploratory. | Only the unseen documents can confirm. |
| **Multiplicity.** | H1 then H2 in order; H2b alone at 5%; H4 and H5 with Holm; R1 then R2 in order; G1 to G3 with Holm. These are separate claims, each at 5%. **Over all of them the chance of some false positive is above 5%.** | The paper lists every test, passed or not, with its p-value. |
| **Labels.** | Two automatic methods disagree on 120 of 1,038 LongDocURL answers. **The main contrast (H2b) depends on the method:** −3.3 [−5.9, −0.5] with rules, −2.1 [−5.3, +0.8] with model-judged labels. On MMLongBench-Doc, a 2026 revision corrected 64 answers. | Human labels are needed (`annotation/`). Until then "right" means "right by the automatic rule". |

## What the data could and could not show

Smallest true difference that a test finds 80% of the time, in points:

| Quantity | Old LongDocURL, 160 documents | Unseen, 236 documents | Seen on old logs |
|---|---|---|---|
| Accuracy gain | 4.0 | 3.3 | +5.3 |
| Yield gain at 10% risk | 4.2 | 3.5 | −0.7 |
| Yield gain minus half the accuracy gain (H2b) | 3.9 | 3.2 | −3.3 |

- H2b has about an 80% chance to pass on the unseen documents **if** the old effect is real and not inflated. Effects picked on old data usually shrink.
- **We cannot say that yield stays the same.** The interval is −3.5 to +2.3 points. A true rise of 2 points fits the data. The correct sentence is:
  "yield did not rise detectably, and it rose by less than half of the accuracy gain".
- An equivalence test with a 2-point margin would need roughly five times as many documents. We do not claim equivalence anywhere.

## Every risk limit, not only 10%

LongDocURL, full loop against one look:

| Limit | One look | Full loop | Yield gain [95%] | Yield gain minus half the accuracy gain [95%] |
|---|---|---|---|---|
| 2% | 2.4 | 2.1 | −0.2 [−2.2, +1.0] | −2.9 [−5.2, −1.1] |
| 5% | 7.9 | 7.3 | −0.6 [−2.8, +2.0] | −3.2 [−5.6, −0.5] |
| **10%** | 14.8 | 14.2 | −0.7 [−3.5, +2.3] | −3.3 [−5.9, −0.5] |
| 15% | 18.9 | 18.2 | −0.8 [−4.1, +2.7] | −3.4 [−6.3, −0.2] |
| 20% | 22.5 | 23.3 | +0.8 [−3.3, +4.5] | −1.8 [−5.5, +1.5] |

The finding holds from 2 to 15% and fades at 20%, where the limit stops binding tightly. At a loose limit nearly all answers may be shown, and yield must
then follow accuracy. With all 1,038 judged labels (completed on 25 December) the yield gain is +1.5 [−1.8, +4.0] at 5%, +1.4 [−2.2, +4.7] at 10% and +4.6 [+0.7, +8.1] at 20%. The rise at 5% in the course paper came from the first 627 labels and is no longer clear. On MMLongBench-Doc accuracy did not rise, so the question does not arise there.
