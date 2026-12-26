"""Run SAGE-Doc on MMLongBench-Doc or LongDocURL and save per-question records.

    python scripts/run_benchmark.py --dataset mmlongbench --root data/mmlongbench \
        --config configs/default.yaml --limit 50 --out runs/mmlb_gate1

Start with --limit 50 (Gate 1 in the proposal). The file can then go to scripts/calibrate.py.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.eval.datasets import load_longdocurl, load_mmlongbench  # noqa: E402
from sagedoc.eval.report import summary  # noqa: E402
from sagedoc.eval.runner import run_items  # noqa: E402
from sagedoc.pipeline import SageDoc  # noqa: E402
from sagedoc.tracing import Tracer, log_metrics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["mmlongbench", "longdocurl"], required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", default="runs/bench")
ap.add_argument("--docs", type=int, default=None, help="random sample of N documents (seeded), all their questions")
ap.add_argument("--per_doc", type=int, default=None, help="max questions per sampled document")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--shard", type=int, default=0, help="this shard's index (split by document)")
ap.add_argument("--num_shards", type=int, default=1)
ap.add_argument("--max_hours", type=float, default=None, help="stop cleanly after this many hours")
ap.add_argument("--resume", action="store_true", help="skip questions already in the output file")
ap.add_argument("--sync_name", default=None, help="push results to GitHub branch `results` under this name every 10 min (needs $GITHUB_TOKEN)")
ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. retrieval.use_dense=false")
ap.add_argument("--doc_list", default=None, help="text file with one doc_id per line; only these documents are run")
a = ap.parse_args()
items = load_mmlongbench(a.root) if a.dataset == "mmlongbench" else load_longdocurl(a.root)
import random  # noqa: E402

if a.doc_list:
    keep = set(Path(a.doc_list).read_text().split("\n"))
    items = [it for it in items if it.doc_id in keep]

if a.docs:
    rng = random.Random(a.seed)
    chosen = set(rng.sample(sorted({it.doc_id for it in items}), a.docs))
    by = {}
    for it in items:
        if it.doc_id in chosen:
            by.setdefault(it.doc_id, []).append(it)
    items = [x for d in sorted(by) for x in (rng.sample(by[d], min(len(by[d]), a.per_doc)) if a.per_doc else by[d])]
items = sorted(items, key=lambda it: it.doc_id)[: a.limit]  # keep whole documents together
if a.num_shards > 1:  # split by document so a document never spans two Kaggle sessions
    docs = sorted({it.doc_id for it in items})
    mine = set(docs[a.shard :: a.num_shards])
    items = [it for it in items if it.doc_id in mine]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
import yaml  # noqa: E402

overrides = {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in a.set)}
sd = SageDoc.from_config(a.config, **overrides)
res_path = out / "results.jsonl"
done = []
if a.resume and res_path.exists():
    from sagedoc.eval.runner import load_records

    done = load_records(res_path)
    seen = {r["qid"] for r in done}
    items = [it for it in items if it.qid not in seen]
    print(f"resuming: {len(seen)} done, {len(items)} to go")
syncer = None
if a.sync_name:
    from sagedoc.eval.sync import Syncer

    syncer = Syncer(out, a.sync_name).start()
try:
    recs = done + run_items(sd, items, res_path, Tracer(out / "trace.jsonl", a.dataset), append=bool(done),
                             max_hours=a.max_hours)
finally:
    if syncer:
        syncer.stop()
s = summary(recs)
log_metrics(s, {"dataset": a.dataset, "config": a.config, "limit": a.limit}, a.dataset)
usage = {k: getattr(m, "c", None) and m.c.usage for k, m in (("reader", sd.reader), ("verifier", sd.verifier))}
print(s)
print("API usage:", usage)
try:
    import torch  # noqa: E402

    for d in range(torch.cuda.device_count()):
        print(f"GPU {d} peak memory: {torch.cuda.max_memory_allocated(d) / 2**30:.1f} GiB")
except ImportError:
    pass
(out / "summary.json").write_text(__import__("json").dumps({"summary": s, "usage": usage, "args": vars(a)}, indent=1))
