"""Agreement between two people, then the error rate of the automatic labels.

    python annotation/analyse_annotations.py agree labels_A.csv labels_B.csv
    python annotation/analyse_annotations.py result labels_A.csv labels_B.csv labels_third.csv key.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

LABELS = ["Right", "Wrong", "Ambiguous", "Cannot tell"]


def read(path):
    return {r["item"]: r for r in csv.DictReader(open(path)) if r.get("part") == "main"}


def agreement(a, b):
    """Raw agreement, Cohen's kappa and Gwet's AC1 over items both people labelled."""
    items = sorted(a.keys() & b.keys())
    x, y = (np.array([LABELS.index(d[i]["label"]) for i in items]) for d in (a, b))
    po, p, q = (x == y).mean(), *(np.bincount(z, minlength=4) / len(items) for z in (x, y))
    pe, m = p @ q, (p + q) / 2
    ac = (m * (1 - m)).sum() / 3
    return {"items": len(items), "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else 1.0, "ac1": (po - ac) / (1 - ac)}, [i for i, u, v in zip(items, x, y) if u != v]


def final_labels(a, b, third):
    items, out = sorted(a.keys() & b.keys()), {}
    for i in items:
        if a[i]["label"] == b[i]["label"]:
            out[i] = a[i]["label"]
        elif i in third:
            out[i] = third[i]["label"]
        else:
            sys.exit(f"{i} is not settled yet")
    return out


def errors(final, key, unclear=None, boots=5000):
    """Weighted chance that the automatic label is wrong, by automatic label and look. unclear: None leaves unclear items out, else 0 or 1."""
    rows = [(k["auto"] == "1", k["look"], float(k["weight"]), k["doc_id"], final[i]) for i, k in key.items() if i in final]
    rows = [(a, look, w, d, lab == "Right" if lab in LABELS[:2] else bool(unclear)) for a, look, w, d, lab in rows if lab in LABELS[:2] or unclear is not None]
    docs = np.unique([r[3] for r in rows], return_inverse=True)[1]
    mult = np.stack([np.bincount(x, minlength=docs.max() + 1) for x in np.random.default_rng(0).integers(0, docs.max() + 1, (boots, docs.max() + 1))])[:, docs]
    w, bad = np.array([r[2] for r in rows]), np.array([r[0] != r[4] for r in rows], float)
    out = {}
    for name, f in (("all", lambda r: True), ("labelled right", lambda r: r[0]), ("labelled wrong", lambda r: not r[0]),
                    ("first look", lambda r: r[1] == "first"), ("last look", lambda r: r[1] == "last")):
        g = np.array([f(r) for r in rows])
        den = mult[:, g] @ w[g]
        out[name] = {"n": int(g.sum()), "error": float((w * bad)[g].sum() / w[g].sum()), "ci": np.percentile(mult[:, g] @ (w * bad)[g] / np.maximum(den, 1e-9), [2.5, 97.5]).tolist()}
    # corrected accuracy: weighted share a person calls right, last look minus first look
    acc = [np.average([r[4] for r in rows if r[1] == k], weights=[r[2] for r in rows if r[1] == k]) for k in ("first", "last")]
    out["accuracy judged by people"] = {"first": float(acc[0]), "last": float(acc[1]), "gain": float(acc[1] - acc[0])}
    return out


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    A, B = read(sys.argv[2]), read(sys.argv[3])
    stats, split = agreement(A, B)
    print(json.dumps(stats, indent=1))
    if sys.argv[1] == "agree":
        Path("disagreements.txt").write_text("\n".join(split))
        print(len(split), "items for the third person, in disagreements.txt")
    else:
        fin, key = final_labels(A, B, read(sys.argv[4])), {r["item"]: r for r in csv.DictReader(open(sys.argv[5])) if r["part"] == "main"}
        for name, u in (("unclear left out", None), ("unclear counted right", 1), ("unclear counted wrong", 0)):
            print(name, json.dumps(errors(fin, key, u), indent=1))
