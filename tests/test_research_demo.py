"""The demo on the offline simulator: upload, planted-instruction report, answer, errors."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402

from app import research_demo as demo  # noqa: E402


def test_demo_flow():
    demo.start("configs/demo.yaml")
    c = TestClient(demo.app)
    s = c.get("/api/state").json()
    assert s["engine"]["kind"] == "simulator" and s["engine"]["calibration"] is None
    assert {x["key"] for x in s["cases"]["cases"]} == {"multi_page", "table", "several_pages", "absent", "failure", "injection"}
    for p in s["cases"]["operating_points"]:
        assert p["answered"] == p["right"] + p["wrong"] and p["doc_risk"] <= p["alpha"]
    for x in s["comparison"]["systems"].values():
        assert abs(x["right"] + x["wrong"] + x["silent"] - 1) < 1e-3
    assert {"sage_wrong", "sage_missed"} <= {x["kind"] for x in s["comparison"]["cases"]}  # its failures are shown too
    pdf = c.get("/api/sample.pdf").content
    up = c.post("/api/upload", files={"file": ("sample.pdf", pdf, "application/pdf")}).json()
    assert up["pages"] == 3 and up["flags"][0]["page"] == 1
    assert c.get(f"/api/live/{up['doc_id']}/page/0.png").headers["content-type"] == "image/png"
    lines = c.post("/api/ask", json={"doc": up["doc_id"], "question": "How many leaks were repaired in Harbour?"}).text.splitlines()
    a = json.loads(lines[-1])["result"]
    assert len(lines) == len(a["steps"]) + 1 and a["status"] == "uncalibrated"
    assert a["calls"]["reader"] >= 1 and a["steps"][0]["action"] == "answer"
    assert not s["engine"]["can_compare"] and c.post("/api/alone", json={"question": "x"}).status_code == 400  # not on the simulator
    assert c.post("/api/upload", files={"file": ("x.pdf", b"hello", "application/pdf")}).status_code == 400
    assert c.post("/api/ask", json={"doc": "nope", "question": "x"}).status_code == 404
    assert c.get("/api/saved/..%2Fsecret/info").status_code == 404
