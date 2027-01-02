"""Bad, locked, rotated and non-PDF uploads get a clear message and leave nothing behind."""
import io

import pytest

pytest.importorskip("fastapi")
pypdf = pytest.importorskip("pypdf")
from fastapi.testclient import TestClient  # noqa: E402


def _pdf(rotate=0, password=None):
    w = pypdf.PdfWriter()
    w.add_blank_page(300, 400)
    if rotate:
        w.pages[0].rotate(rotate)
    if password:
        w.encrypt(password)
    b = io.BytesIO()
    w.write(b)
    return b.getvalue()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SAGE_STORE", str(tmp_path))
    from sagedoc import api

    return TestClient(api.app), tmp_path


def send(c, name, data):
    return c.post("/documents", files={"file": (name, data, "application/pdf")})


def test_bad_uploads_are_refused_cleanly(client):
    c, store = client
    assert send(c, "a.txt", b"hello").status_code == 400
    assert send(c, "a.pdf", b"not a pdf at all").status_code == 400
    broken = send(c, "b.pdf", _pdf()[:60])
    assert broken.status_code == 400 and "could not be read" in broken.json()["detail"]
    locked = send(c, "c.pdf", _pdf(password="secret"))
    assert locked.status_code == 400
    assert not [p for p in store.rglob("*.pdf")]  # nothing left on disk


def test_rotated_pdf_and_duplicate_upload(client):
    c, _ = client
    a = send(c, "r.pdf", _pdf(rotate=90))
    assert a.status_code == 200
    assert send(c, "copy.pdf", _pdf(rotate=90)).json()["doc_id"] == a.json()["doc_id"]  # same bytes, same document
