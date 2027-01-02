# Hostile review of the research version

25 December 2026. Written by the same AI assistant that did the work, acting as an unfriendly reviewer. **It is not an independent or human review.** An outside reader is still needed.

**Verdict as that reviewer: reject at a main conference (4/10), borderline accept at a workshop (6/10).**

| # | Objection | Is it right? | What was done, or what is left |
|---|---|---|---|
| 1 | *Everything rests on logs you had read.* | Yes. | **Answered on 26 December.** The fixed tests ran once on 1,287 unseen questions: H1, H2, H2b, H4, H5, R1 and R2 supported, R3 not. The rest is still labelled exploratory. |
| 2 | *You tried six rules and report the best.* | Yes. | Picking the rule on half of the documents and measuring on the other half cuts the gain from +2.1 to about +1.5 points on LongDocURL (+4.1 to +2.7 with judged labels), and to 0 on MMLongBench-Doc. Both are in the paper. **R3 then failed on unseen documents** (+1.2 [−1.5, +3.5]), so the reviewer was right. |
| 3 | *The check rule works on one benchmark only.* | Yes. | Stated in the abstract. MMLongBench-Doc has few shown answers and many scans, so there is little to gain or detect, but we cannot prove that this is the reason. |
| 4 | *"Unchanged" is trivially true if the loop stopped at once. Then there was no check.* | Partly. 223 LongDocURL answers stopped at the first look, 241 were looked at again and stayed the same. | The two groups are now reported apart. The second group is right as often as the first (59 against 61%), with much lower first scores, so the check does add information. |
| 5 | *"Look Again, Then Trust" (December 2026) already uses stability under a second look.* | Yes, on single images, with agreement with the full-image answer as the target. | Cited as the closest work. Our claim is limited to certified yield against reference answers on long documents, and to the paired comparison with using the same looks for new answers. |
| 6 | *That retrieval hurts abstention is known (DeclineCraft, Over-Searching).* | Yes. | Cited. No priority claimed. |
| 7 | *The theory is one line of algebra.* | Yes. | Called an identity with elementary consequences. No theorem claimed. |
| 8 | *One weak system at 30 to 40% accuracy. A better verifier could remove the effect.* | Possible. | A second, unrelated system (Gemma 4) was run on 745 questions from 132 unseen documents. **None of its four fixed tests is supported after correction.** Accuracy +3.2 [+1.4, +5.0], yield −1.6 [−10.9, +1.6], check +1.2 [−6.2, +5.9]. Only the direction of accuracy against yield agrees. It is also small, uses keyword search only, and has the same kind of weak self-confidence. A strong commercial system was not run because of cost. |
| 9 | *You do not run published systems.* | Yes. | Only our versions of their ideas, on our records. The table says so. A small trained trigger was added after this objection. On LongDocURL it learns the refusal rule (99% the same choices) and does not beat it. The published SIM-RAG and Stop-RAG models were not run. |
| 10 | *Labels are automatic and noisy.* | Yes. 120 of 1,038 answers differ between two methods. After completing the judged labels, H2b passes with rule labels (−3.3 [−5.9, −0.5]) and **not** with judged labels (−2.1 [−5.3, +0.8]) on old data. The check rule passes with both (+2.1 and +4.1). | Blinded package for two annotators is ready. No human label exists. This is the largest open threat to validity. |
| 11 | *You saw the accuracy of one unseen shard.* | Yes. | Disclosed in both protocols and the paper. Tests H1 to H5 were fixed before. R1 to R3 were not blind to those numbers. |
| 12 | *Many tests at 5% each.* | Yes. | Every test is listed with its p-value; the family structure is written down before the run. The chance of one false positive over all of them is above 5%, and we say so. |
| 13 | *10% risk with 25% coverage means about 40% of shown answers are wrong. Who would use that?* | Fair. | The paper states it in Section 3. The study is about what to measure, not a product. |
| 14 | *The check costs all the extra looks to gain two points.* | Fair. | Cost is in the table. For accuracy alone, the refusal rule is cheaper. |
| 15 | *Your own second system shows that a plain redraft gives the same agreement signal, so the "second look" is not what matters.* | Fair for that system: G4 is not supported and points the other way (−3.7 [−9.8, +2.0]). | Reported in Section 5.8. The first system has no redraft arm, so it cannot answer this. A redraft arm is the next GPU experiment. |

## What would change the verdict

1. *(Partly done.)* H2b passed on unseen documents. R3 did not, in either system.
2. Two people label the sample and the sign of the main gains survives.
3. One stronger reader and one trained trigger are run on the same questions.

## Outside review of the idea report, 26 December 2026

Overall 5.8/10: idea 7, evidence 4; course project strong accept, workshop borderline, main conference reject. The reviewer is not named, and we do not count the review as one by a human expert.

| Point | Holds? | What was done |
|---|---|---|
| A limit of 10% of all questions can mean 50% wrong among shown answers | **Yes.** It is 41% on LongDocURL and 49% on MMLongBench-Doc for one look. | New analysis with a limit on shown answers (`scripts/shown_error.py`, paper Section 5.9). At 10% neither system can show more than about 1% of questions. The abstract now defines the limit. |
| The central claim is not confirmed | **It was right when written.** | The final unseen test ran as fixed on 26 December, and the central claim passed. The check did not. |
| Separate the tests fixed before and after the partial seal breach | **Yes.** | H1 to H5 came before, R1 to R3 after. Now listed together in `PROTOCOL_2.md`. |
| The effect may come from weak models | **Possible.** | Not solved. Needs a stronger reader. |
| New evidence or a second try? | **Open** for the first system. | The second system has this control and found no advantage for new evidence as a check. |
| MMLongBench-Doc-V2 corrects 106 annotations | **Yes.** We had written only the 64 changed reference answers. | Paper corrected. We have not rescored. |
| Check that the adaptive loop keeps the guarantee, and how documents are weighted | **Already done.** Proposition 1 covers any stopping rule. The guarantee weights documents equally, and the main comparison is repeated with questions weighted equally. | None. |
| Prespecify a margin before claiming "no improvement" | **Right, and we make no such claim.** An equivalence test would need about five times the documents. | None. |
| Look Again, Then Trust includes document benchmarks | **Yes**, single page images (DocVQA, InfographicVQA, ChartQA). | Wording made precise. |
| Cite selective question answering (Kamath et al., ACL 2020) | **Yes.** | Added. |
