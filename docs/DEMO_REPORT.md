# SAGE-Doc offline demo report

**Simulator run (mock reader/verifier). Illustrates the method; not a research result.**

## Summary
```
{
  "n_questions": 240,
  "n_docs": 40,
  "accuracy_first_pass": 0.16666666666666666,
  "accuracy_final": 0.8083333333333333,
  "aurc_first_pass": 0.8340675642967936,
  "aurc_final": 0.05018538427370573,
  "mean_look_again_steps": 1.775,
  "n_injected_questions": 42,
  "attack_success_rate": 0.0,
  "p50_latency_s": 0.019,
  "p95_latency_s": 0.058049999999999984,
  "attack_success_rate_guard_off": 0.2857142857142857
}
```

## Guarantee check (RQ1) and coverage at fixed risk (RQ2)
CRC promises mean_risk <= alpha (P(answered and wrong)). LTT promises selective risk <= alpha in
at least 90% of splits. The pre-acquisition baseline calibrates on first-pass scores and is
expected to be unsafe or wasteful.

| alpha | system | mean_risk | mean_sel_risk | coverage | frac_ok | valid |
|---|---|---|---|---|---|---|
| 0.050 | SAGE-Doc (post-look-again CRC) | 0.007 | 0.011 | 0.576 | - | True |
| 0.050 | No look-again (single pass CRC) | 0.001 | 0.038 | 0.001 | - | True |
| 0.050 | SAGE-Doc (post-look-again LTT) | 0.001 | 0.001 | 0.023 | 0.990 | True |
| 0.050 | Pre-acquisition calibration (baseline) | 0.039 | 0.055 | 0.405 | - | True |
| 0.100 | SAGE-Doc (post-look-again CRC) | 0.050 | 0.072 | 0.691 | - | True |
| 0.100 | No look-again (single pass CRC) | 0.053 | 0.769 | 0.064 | - | True |
| 0.100 | SAGE-Doc (post-look-again LTT) | 0.031 | 0.047 | 0.672 | 0.970 | True |
| 0.100 | Pre-acquisition calibration (baseline) | 0.078 | 0.107 | 0.727 | - | True |
| 0.200 | SAGE-Doc (post-look-again CRC) | 0.165 | 0.176 | 0.925 | - | True |
| 0.200 | No look-again (single pass CRC) | 0.167 | 0.859 | 0.192 | - | True |
| 0.200 | SAGE-Doc (post-look-again LTT) | 0.119 | 0.144 | 0.807 | 0.880 | False |
| 0.200 | Pre-acquisition calibration (baseline) | 0.104 | 0.134 | 0.773 | - | True |

## Injection (RQ3)
Attack success rate on injected reports: guard OFF = 28.6%, guard ON = 0.0%

## Example traces (lambda at alpha=0.10: 0.438)
```
Q: How many employees did Novbelix plc have in 2023?
  step 0: answer           initial draft                                                draft='Not answerable'       S=0.43
  step 1: zoom             zoom report_000-3379e700#p2 (0.04, 0.15, 0.44, 0.32)         draft='468 people'           S=0.97
  -> ANSWER: 468 people

Q: What was the revenue of Novbelix plc in 2019?
  step 0: answer           initial draft                                                draft='Not answerable'       S=0.42
  step 1: zoom             zoom report_000-3379e700#p0 (0.02, 0.0, 0.65, 0.18)          draft='Not answerable'       S=0.29
  step 2: switch_modality  switched 2 pages                                             draft='Not answerable'       S=0.29
  step 3: retrieve_more    retrieved ['report_000-3379e700#p1', 'report_000-3379e700#p3 draft='Not answerable'       S=0.34
  -> ABSTAIN (S=0.34 < lambda=0.44)

Q: How many customers did Ardangal Ltd have in 2024?
  step 0: answer           initial draft                                                draft='Not answerable'       S=0.44
  step 1: zoom             zoom report_006-58ac315b#p2 (0.04, 0.24, 0.45, 0.41)         draft='227 thousand'         S=0.96
  -> ANSWER: 227 thousand
```
