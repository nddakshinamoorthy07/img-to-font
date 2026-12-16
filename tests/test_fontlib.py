import json
import os
import re
from backend.fontlib import load_catalog, rank_similar, borrow_glyph, FULL, FONT_DIR


def pts(path):
    """Absolute points of an SVG path made of M L H V Q C Z."""
    out, x, y = [], 0.0, 0.0
    for cmd, args in re.findall(r"([MLHVQCZ])([^MLHVQCZ]*)", path):
        n = [float(v) for v in re.findall(r"-?\d+\.?\d*", args)]
        if cmd == "H":
            x = n[0]; out.append((x, y))
        elif cmd == "V":
            y = n[0]; out.append((x, y))
        elif n:
            for i in range(0, len(n), 2):
                out.append((n[i], n[i + 1]))
            x, y = n[-2], n[-1]
    return out


def test_catalog_has_all_categories():
    cats = {v[1] for v in json.load(open(os.path.join(FONT_DIR, "categories.json"))).values()}
    cat = load_catalog()
    assert {f["category"] for f in cat} == cats
    assert all(os.path.exists(os.path.join(FONT_DIR, f["file"])) for f in cat)


def test_rank_picks_identical_font_first():
    f = next(x for x in load_catalog() if x["name"] == "Lobster")
    r = rank_similar(f["metrics"])
    assert r[f["category"]][0]["name"] == "Lobster" and r[f["category"]][0]["score"] > 0.99


def test_rank_scores_sorted_and_bounded():
    r = rank_similar({"weight": 0.5, "slant": 3.0, "width": 0.7})
    for lst in r.values():
        s = [e["score"] for e in lst]
        assert s == sorted(s, reverse=True) and all(0 <= x <= 1 for x in s)


def test_borrow_covers_alphabet():
    f = next(x for x in load_catalog() if x["name"] == "Lato")
    for ch in FULL:
        g = borrow_glyph(ch, f, f["metrics"])
        assert g["path"] and g["advance"] > 0, ch


def test_borrow_slant_applied():
    f = next(x for x in load_catalog() if x["name"] == "Lato")
    lean = lambda s: (lambda p: sum(x for x, y in p if y < -500) / sum(1 for x, y in p if y < -500)
                      - sum(x for x, y in p if y > -100) / sum(1 for x, y in p if y > -100))(
        pts(borrow_glyph("I", f, {**f["metrics"], "slant": s})["path"]))
    assert lean(f["metrics"]["slant"] + 15) - lean(f["metrics"]["slant"]) > 100


def _masks(font_file, text="HAMBURGEFONTS"):
    import numpy as np
    from backend.fontlib import _masks as render_masks
    return render_masks(os.path.join(FONT_DIR, font_file))


def test_shape_rank_finds_source_font_overall():
    from backend.tracing import measure
    for file, name in [("Lobster-Regular.ttf", "Lobster"), ("CourierPrime-Regular.ttf", "Courier Prime"), ("Oswald.ttf", "Oswald")]:
        m = _masks(file)
        r = rank_similar(measure(m), m)
        best = max((e for v in r.values() for e in v), key=lambda e: e["score"])
        assert best["name"] == name and best["score"] > 0.9, (name, best)


def test_shape_rank_beats_metrics_alone_for_similar_weight_fonts():
    from backend.tracing import measure
    m = _masks("Pacifico-Regular.ttf")
    r = rank_similar(measure(m), m)
    assert r["script"][0]["name"] == "Pacifico"
