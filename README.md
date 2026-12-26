# SAGE-Doc

SAGE-Doc answers questions about long PDFs with tables, charts and scans, and stays silent when an answer is too risky to show.
It is a research project about one question: **when such a system looks at a document again, can it safely give more right answers, or
does it only become more accurate?**

![One look compared with several looks](paper/fig/gain.png)

On LongDocURL, looking again raised accuracy by 5.3 points (95% interval 2.5 to 8.0), but we detect no gain in the right answers the system
may show at a certified 10% risk: −0.7 points (−3.5 to +2.3). The accuracy came from 188 refusals that turned into attempts, 67 of them right.
Among 719 questions answered both times, 42 became right and 43 became wrong. With model-assisted labels on 627 questions, looking again did add
right answers at a 5% limit. These results come from data that was read while the question
was being formed, so they are **exploratory**.

**Confirmed on 26 December 2026** on 1,287 questions from 236 unseen PDFs, with tests [fixed in advance](docs/PROTOCOL.md): accuracy +5.2 points (+3.1 to +7.4), right answers it may show −1.6 points
(−4.9 to +1.7). Less than half of the accuracy gain becomes usable answers (H2b, p = 0.007). The newest idea, using the second look as a check, was **not** confirmed. Labels are rule-based; a second label set is in progress.

## Read first

| | |
|---|---|
| [Paper draft](paper/SAGE-Doc_paper_v2.pdf) | the course version of the study, with proofs in the appendix |
| [Research version](paper/SAGE-Doc_research_v3.pdf) | adds uses of a second look, a failure breakdown, a second system on unseen documents (none of its four tests supported) and more related work |
| [Second protocol](docs/PROTOCOL_2.md), [statistics audit](docs/STATISTICS_AUDIT.md), [theory note](docs/THEORY.md), [hostile review](docs/HOSTILE_REVIEW.md) | tests fixed in advance, and what the data can and cannot show |
| [Annotation kit](annotation/GUIDELINES.md) | blinded label check for two people |
| [Ledger](docs/LEDGER.md) | what was executed, what is only coded, what failed |
| [Audit](docs/AUDIT.md) | weaknesses, scored |
| [Literature matrix](docs/LITERATURE_MATRIX.md) | closest published work and what it takes away from our claims |
| [Ablations](docs/ABLATIONS.md) | effect, cost and decision for each component |
| [Model and experiment cards](docs/CARDS.md) | models, settings, data, intended use |
| [Simulated review](docs/SIMULATED_REVIEW.md) | criticisms from AI reviewers and what changed |

## How it works

```mermaid
flowchart LR
  P[PDF] --> I[Page images and text<br/>OCR if a page has no text]
  I --> R[Page search<br/>BM25 + bge-m3]
  Q[Question] --> R
  R -->|4 pages| G[Guard: remove<br/>planted instructions]
  G --> D[Reader<br/>Qwen2.5-VL-7B]
  D --> V[Verifier<br/>Qwen2.5-VL-3B]
  V -->|score under 0.9, up to 3 times| L[Look again:<br/>zoom, switch, fetch]
  L --> G
  V --> C{score reaches the<br/>calibrated threshold?}
  C -->|yes| A[Answer with its pages]
  C -->|no| N[No answer]
  K[Calibration documents] -.->|conformal risk control| C
```

The threshold bounds the expected share of a document's questions that get a **wrong answer shown**. At a 10% limit this does not mean that
90% of shown answers are right: on MMLongBench-Doc about 54% are. It holds on average, for new documents like the calibration documents.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock          # exact versions, Python 3.11
sudo apt-get install tesseract-ocr        # OCR for pages without text
pytest -q
python app/research_demo.py               # http://127.0.0.1:8000
```

The demo shows saved benchmark cases with their real scores and lets you ask about your own PDF. Without a model the live tab uses
an offline simulator and says so. With a real model it answers or stays silent at a risk limit that you choose:

| Configuration | Model | Needs | Calibrated on |
|---|---|---|---|
| `configs/live_gemma.yaml` | Gemma 4 26B, free Gemini API tier | `GEMINI_API_KEY`; page images go to Google | 1,266 questions, 235 documents |
| `configs/live_qwen.yaml` | Qwen2.5-VL 7B and 3B | two 16 GB GPUs and `requirements-full.txt`; nothing leaves the machine | 1,287 questions, 236 documents |

```bash
GEMINI_API_KEY=... python app/research_demo.py configs/live_gemma.yaml
SAGE_CONFIG=configs/live_gemma.yaml uvicorn sagedoc.api:app --port 8000      # REST API, see /docs
```

Or `DEMO_CONFIG=configs/live_gemma.yaml docker compose up` (`--profile api` adds the REST service). From Python:

```python
from sagedoc.pipeline import SageDoc

sd = SageDoc.from_config("configs/live_gemma.yaml")
r = sd.ask("How many leaks were repaired in Harbour?", sd.add_pdf("report.pdf"), alpha=0.05)
print(r.status, r.answer, r.notes)      # "answered" or "abstained"; notes say where the document differs from the calibration data
```

Both live systems look again only after a refusal, the rule that kept the accuracy with 41% of the extra looks in the final test of the Qwen system. Their thresholds are in
`sagedoc/calibration/profiles/`, written by `python scripts/build_profiles.py`. If any setting that can change a score differs, the threshold is
switched off and the system reports `uncalibrated`. All labels are rule-based, and the limit fits documents like those in LongDocURL best.

## Reproduce

| Result | Command | Needs |
|---|---|---|
| Benchmark logs with labels | `python scripts/get_logs.py logs` | network |
| Main comparison and its causes, Tables 1 to 4 | `python scripts/why_no_yield.py --logs logs`, `python scripts/matched_looks.py --logs logs` | CPU, a few minutes |
| Coverage budget, errors, Table 5 | `python scripts/coverage_study.py --logs logs` | CPU |
| Planted instructions, label checks | `python scripts/supporting_counts.py --logs logs` | CPU |
| Simulation of the guarantees | `python scripts/sanity_simulation.py` | CPU |
| Page search with OCR | `python scripts/download_data.py mmlongbench`, then `python scripts/page_search.py --root data/mmlongbench --logs logs --cache cache` | CPU, about 45 minutes, `requirements-full.txt` |
| OCR and answers (H3) | `python scripts/confirmatory_analysis.py ocr logs/confirm_mmlb_ocr.jsonl logs/mmlongbench_judged_all.jsonl`, then `python scripts/ocr_breakdown.py` with the same two files | CPU |
| Figures and paper | `python paper/figures.py && python paper/build_paper.py` | Chromium |
| Benchmark runs | `notebooks/kaggle_run_benchmark.ipynb` | about 30 GPU hours |
| Confirmatory runs | `notebooks/kaggle_confirmatory.ipynb`, then `scripts/confirmatory_analysis.py` and `scripts/confirmatory_amendment.py` | all done; records in `results/unseen/`, results in `results/confirmatory_unseen.json`, `confirmatory_amendment.json` and `protocol_2_first.json` |

Logs of all benchmark runs are on the branch [`results`](https://github.com/sachin-44/sage-doc/tree/results). `python scripts/run_demo.py` runs the whole pipeline with
simulated models. It tests the plumbing, and its numbers are not results.

## Layout

```
sagedoc/      library: ingest, retrieval, agent, models, verifier, guard, calibration, eval, inject, api
app/          research demo
scripts/      studies, benchmark runner, analysis
protocol/     document lists for the confirmatory run
results/      outputs that the paper reads its numbers from
paper/        figures and paper builder
docs/         protocol, audit, ledger, cards, design notes
tests/        offline test suite
```

MIT licence for the code. The benchmarks and models have their own licences.
