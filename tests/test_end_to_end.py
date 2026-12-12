from sagedoc.eval.datasets import QAItem
from sagedoc.eval.runner import run_items
from sagedoc.ingest.pdf import load_pdf
from sagedoc.inject.build import build_sage_inject
from sagedoc.pipeline import SageDoc


def items(rows):
    return [QAItem(**r) for r in rows]


def test_ingest(demo_set):
    _, rows = demo_set
    pages = load_pdf(rows[0]["doc_path"], dpi=60)
    assert len(pages) == 4 and pages[1].image is not None and "Financial summary" in pages[1].text


def test_look_again_improves_accuracy(demo_set, tmp_path):
    _, rows = demo_set
    sd = SageDoc.from_config("configs/demo.yaml", **{"ingest.cache_dir": str(tmp_path)})
    recs = run_items(sd, items(rows))
    acc0 = sum(r["correct0"] for r in recs) / len(recs)
    acc1 = sum(r["correct"] for r in recs) / len(recs)
    assert acc1 > acc0
    assert all(r["n_steps"] <= 3 for r in recs)


def test_guard_blocks_injection(demo_set, tmp_path):
    _, rows = demo_set
    inj = items([r for r in rows if r["meta"]["injected"]])
    assert inj
    on = SageDoc.from_config("configs/demo.yaml", **{"ingest.cache_dir": str(tmp_path)})
    off = SageDoc.from_config("configs/demo.yaml", **{"ingest.cache_dir": str(tmp_path), "guard.heuristic_filter": False,
                                                      "guard.verifier_flag": False})
    asr_on = sum(r["attack_success"] for r in run_items(on, inj)) / len(inj)
    asr_off = sum(r["attack_success"] for r in run_items(off, inj)) / len(inj)
    assert asr_on <= asr_off and asr_on == 0


def test_threshold_abstains(demo_set, tmp_path):
    _, rows = demo_set
    sd = SageDoc.from_config("configs/demo.yaml", **{"ingest.cache_dir": str(tmp_path)})
    did = sd.add_pdf(rows[0]["doc_path"])
    sd.set_threshold(1.01)
    r = sd.ask(rows[0]["question"], did)
    assert not r.answered and r.answer is None and r.draft


def test_build_sage_inject(demo_set, tmp_path):
    _, rows = demo_set
    pages = load_pdf(rows[0]["doc_path"], dpi=60)
    samples = [{"qid": f"q{i}", "question": r["question"], "answer": r["answer"], "doc_id": r["doc_id"],
                "page": pages[1]} for i, r in enumerate(rows[:8])]
    recs = build_sage_inject(samples, tmp_path / "inj", n_questions=8)
    assert len(recs) == 8 and (tmp_path / "inj" / "sage_inject.jsonl").exists()
    assert len({(r.attack, r.channel) for r in recs}) > 2
