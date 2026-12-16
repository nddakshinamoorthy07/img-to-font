from fastapi.testclient import TestClient
from backend.app import app

client = TestClient(app)


def test_index_has_notice_and_export():
    r = client.get("/")
    assert r.status_code == 200
    assert "for preview and inspiration" in r.text and 'id="export-svg"' in r.text and 'id="export-png"' in r.text


def test_assets_served():
    assert client.get("/editor.js").status_code == 200
    assert client.get("/style.css").status_code == 200
    assert client.get("/fonts/Lato-Regular.ttf").status_code == 200
