import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


def test_api_roundtrip(demo_set, tmp_path, monkeypatch):
    monkeypatch.setenv("SAGE_STORE", str(tmp_path))
    from sagedoc import api

    c, row = TestClient(api.app), demo_set[1][0]
    assert c.post("/ask", json={"question": "x"}).status_code == 404  # no document yet
    with open(row["doc_path"], "rb") as fh:
        r = c.post("/documents", files={"file": ("r.pdf", fh, "application/pdf")})
    assert r.status_code == 200
    q = {"question": row["question"], "doc_id": r.json()["doc_id"]}
    out = c.post("/ask", json=q).json()
    assert out["status"] == "uncalibrated" and out["answer"] is None and out["steps"]
    lines = [json.loads(x) for x in c.post("/ask/stream", json=q).text.splitlines()]
    assert [x["step"] for x in lines[:-1]] == lines[-1]["result"]["steps"] == out["steps"]
    assert "sagedoc_requests_total 2" in c.get("/metrics").text
    assert c.post("/ask", json={**q, "alpha": 0.1}).status_code == 400  # the simulator has no calibrated limits
    assert c.post("/ask", json={**q, "question": " "}).status_code == 400
    assert c.delete(f"/documents/{q['doc_id']}").status_code == 200 and c.get("/documents").json() == []
