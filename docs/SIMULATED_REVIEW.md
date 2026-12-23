# Simulated peer review

**These are not human reviews.** On 23 December 2026 three AI agents (Claude) that had not taken part in the work were asked to attack the paper draft, code,
documents and demo. They shared a model family with the author's assistant, so they can share its blind spots. Seven roles were covered.

## Round 1

| Role | Score | Recommendation |
|---|---|---|
| Conformal prediction theorist | 6 | minor revision |
| Applied statistician | 4 | major revision |
| Document AI researcher | 4 | reject |
| Security researcher | 3 as a contribution, acceptable as a check | |
| Area chair | 4 main conference, 6 workshop | |
| Reproducibility reviewer | 5 | |
| University examiner | 7 | |

| Criticism | Checked? | What changed |
|---|---|---|
| The LongDocURL accuracy gain is refusals turning into attempts, and the paper did not say so | confirmed: 188 refusals became answers, 67 right; 349 to 348 right among 719 questions answered twice | now the main explanation (Section 5.2, `scripts/why_no_yield.py`) |
| The drop in the share of right drafts shown is what dilution predicts | confirmed: 35.4% expected, 35.5% observed | the claim that looking again damages the score is withdrawn |
| "Extra looks at equal risk were never compared" is false | confirmed in BCEA's Table 1 and BalanceRAG | claim deleted, both cited |
| On MMLongBench-Doc "accuracy does not move" hides a trade | confirmed: +2.8 points of right real answers against fewer correct refusals | reported in the abstract and Table 1 |
| "74% out of reach of any verifier" ignores refusals | confirmed: 59% if refusals could be credited | both numbers given |
| H2 is nearly automatic | agreed | H2 kept as frozen, H2b added before any run, title now rests on H2b |
| Intervals ignored calibration uncertainty | confirmed, intervals were too narrow | thresholds recomputed inside every resample |
| Risk is matched per document, yield counted per question | confirmed | both weightings in Table 1, same conclusion |
| Abstract hid the weaker judged-label result | agreed | stated in the abstract |
| OCR result used another embedder than the logged runs, and the point is partly known | confirmed | both baselines given, two papers cited, claim narrowed |
| Guard tuning overlapped with the test pairs | confirmed | disclosed |
| Frozen script skipped failed questions | confirmed | amendment counts them as wrong |
| Main results could not be rebuilt from public files | confirmed | labels committed, `scripts/get_logs.py`, `scripts/supporting_counts.py` |
| Confirmatory sessions recorded no versions; a bad token could lose a session | confirmed | `run_info.json`, upload test before any GPU work, hard failure at the end |
| Demo: no health route, silent empty question, stale answer after a failed upload, result card without an engine label | confirmed | fixed |
| Number mismatches between documents | confirmed | corrected |

Not fixed, because they need GPU time: a redraft arm on unchanged evidence, single-tool arms, other stopping levels, a second verifier, a visual
search arm, adaptive attacks.
