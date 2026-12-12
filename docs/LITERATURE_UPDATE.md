# Literature re-check for novelty (12 Dec 2026)

Searched arXiv and the web for 2026 work on conformal / calibrated abstention in multimodal or
agentic RAG, visual-document QA with abstention, and prompt-injection defences for document RAG.

**Verdict: the novelty claim holds.** No paper found combines (1) multi-page visually rich document
retrieval, (2) an agentic look-again loop, (3) a conformal error-rate guarantee calibrated after
that loop, and (4) a measured injection defence with a new test set. Several 2026 papers touch one
or two of these and should be added to the related-work section.

| Paper | What it does | Overlap | Gap SAGE-Doc fills |
|---|---|---|---|
| [Rehman & Yeh, *Adaptive Retrieval, Selective Answers: Evaluating Conformal Factuality in Agentic RAG*, arXiv 2610.34872](https://arxiv.org/pdf/2610.34872) | Conformal factuality filtering after an agentic text-retrieval loop; HotpotQA, NQ, TriviaQA; 60 questions each | **Closest new work.** Agentic RAG + conformal, calibrated after retrieval | Text only (Wikipedia passages), claim filtering not answer/abstain risk control, conformal threshold does not interact with look-again tools, no visual docs, no injection. Cite and contrast directly. |
| [Xu et al., *BCEA*, arXiv 2606.16667](https://arxiv.org/html/2606.16667) | Answer / abstain / acquire zoomed crops with post-acquisition conformal calibration | Already in the proposal | Single natural images, no retrieval, no multi-page documents, no adversarial content |
| [*Conformal Abstention: Faithfulness Guarantees for RAG* (TMLS, Jul 2026)](https://www.tmls.nyc/research/conformal-abstention-rag) | Conformal abstention layer bounding unfaithful answers in RAG; analytical, no experiments | Same guarantee type | Text, single-pass, no agentic loop, no experiments. Useful for its "coverage cost depends on score separability" argument |
| [Madhusudhan et al., *Knowing When Not to Answer* (MM-AQA), arXiv 2604.14799](https://arxiv.org/html/2604.14799v1) | Benchmark of multimodal abstention; one subset built from MMLongBench-Doc; finds VLMs rarely abstain | Motivation; uses our benchmark | No guarantee, no retrieval loop, no injection. Good motivation citation |
| [Torres et al., *FinAbstain*, arXiv 2607.24875](https://arxiv.org/html/2607.24875v1) | Multi-agent RAG for financial forecasting with conformal sets and abstention | Calibrated abstention in multimodal RAG | Results are simulated; modalities are text + numeric series, not page images; no injection |
| [Gu et al., *Evidence-Calibrated Selective Decoding*, arXiv 2611.18670](https://arxiv.org/html/2611.18670) | Crops + selective answering for VQA with a Hoeffding bound | Look-again idea | Single images, not conformal, not yet evaluated |
| [Zhang et al., *Render Before Reading*, arXiv 2609.36121](https://arxiv.org/html/2609.36121v1) | Renders untrusted text as images to reduce injection | Injection defence | Opposite direction (text→image); not document RAG; no abstention. Useful baseline idea |
| [Lee & Choi, *Beyond the Verdict* (Mind2Web-Injection), arXiv 2609.05535](https://arxiv.org/abs/2609.05535) | 9,954 web screenshots with visual injections and evidence boxes | Visual injection benchmark | Web-agent screenshots, not document QA; SAGE-Inject stays distinct |
| [Hu et al., *VisDocAgentBench*, arXiv 2608.17889](https://arxiv.org/pdf/2608.17889) | Agents vs static retrievers on visual documents | Agentic visual-doc retrieval | No abstention, calibration or injection |
| [*Doc-V\**, ACL 2026](https://aclanthology.org/2026.acl-long.2129/) | Coarse-to-fine interactive visual reasoning for multi-page doc VQA | Look-again style loop | No guarantee, no injection. Strong baseline candidate |

**Recommended wording change for the proposal/paper:** replace "no published system combines all
four" with "to our knowledge, no published system combines all four; the closest work applies
conformal factuality to text-only agentic RAG [Rehman & Yeh 2026] or post-acquisition conformal
calibration to single images [BCEA]". Re-run this search before submission.

**Two extra contributions this codebase makes easy to claim (both cheap):**
1. *Document-level (group) conformal risk control* for multi-question documents (implemented),
   plus a planned ablation comparing it with question-level calibration on clustered questions.
2. *Image-only vs text+image injection channels* in SAGE-Inject, which separates what a text
   filter can catch from what needs a visual verifier.
