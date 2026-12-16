import builtins
from fastapi.testclient import TestClient
from backend.app import app
from backend.fontlib import FULL
from tests.conftest import TEXT

client = TestClient(app)


def post(png):
    return client.post("/api/analyze", files={"image": ("a.png", png)})


def test_full_alphabet_present(lettering_png):
    r = post(lettering_png)
    assert r.status_code == 200
    assert set(FULL) <= set(r.json()["glyphs"])


def test_source_flags(lettering_png):
    g = post(lettering_png).json()["glyphs"]
    traced = {c for c, v in g.items() if v["source"] == "traced"}
    assert traced <= set(TEXT) and len(traced) >= 8
    assert sum(v["source"] == "borrowed" for v in g.values()) >= 20


def test_too_few_letters_422_still_returns_similar(blank_png):
    r = post(blank_png)
    assert r.status_code == 422
    j = r.json()
    assert j["error"] == "too_few_letters" and j["similar"]


def test_nothing_written_to_disk(lettering_png, monkeypatch):
    real = builtins.open

    def guard(f, mode="r", *a, **k):
        assert not any(c in mode for c in "wax+"), f"write attempted: {f}"
        return real(f, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", guard)
    assert post(lettering_png).status_code == 200


def test_palette_and_settings_present(lettering_png):
    j = post(lettering_png).json()
    assert len(j["palette"]) >= 2 and j["palette"][0]["hex"].startswith("#")
    assert set(j["settings"]) == {"weight", "slant", "width", "letterSpacing", "lineHeight"}
    assert j["similar"]
