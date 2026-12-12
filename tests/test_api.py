import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


def test_api_roundtrip(demo_set):
    from sagedoc import api

    c = TestClient(api.app)
    _, rows = demo_set
    with open(rows[0]["doc_path"], "rb") as fh:
        r = c.post("/documents", files={"file": ("r.pdf", fh, "application/pdf")})
    assert r.status_code == 200
    doc_id = r.json()["doc_id"]
    out = c.post("/ask", json={"question": rows[0]["question"], "doc_id": doc_id}).json()
    assert "answered" in out and out["trace"]
    assert "sagedoc_requests_total 1" in c.get("/metrics").text
