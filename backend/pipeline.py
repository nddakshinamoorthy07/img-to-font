import numpy as np

from backend.fontlib import CAP, FULL, borrow_glyph, load_catalog, rank_similar
from backend.letters import scan_letters
from backend.palette import extract_palette
from backend.tracing import measure, trace_glyph

MIN_LETTERS = 5
DESCENDERS = set("gjpqy,;Q")
UPPER = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


class TooFewLetters(Exception):
    def __init__(self, similar):
        super().__init__("too_few_letters")
        self.similar = similar


def _average_metrics():
    ms = [f["metrics"] for f in load_catalog()]
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def analyze(img: np.ndarray) -> dict:
    found = scan_letters(img)
    if len(found) < MIN_LETTERS:
        raise TooFewLetters(rank_similar(_average_metrics()))
    masks = {d["char"]: d["mask"] for d in found}
    metrics = measure(masks)
    tall = [d["box"][3] for d in found if d["char"] in UPPER] or [max(d["box"][3] for d in found)]
    cap_px = float(np.median(tall))
    base = float(np.median([d["box"][1] + d["box"][3] for d in found if d["char"] not in DESCENDERS]
                           or [d["box"][1] + d["box"][3] for d in found]))
    scale = CAP / cap_px
    glyphs = {}
    for d in found:
        g = trace_glyph(d["mask"], scale, d["box"][1] - base)
        glyphs[d["char"]] = {**g, "source": "traced"}
    similar = rank_similar(metrics, masks)
    best = max((e for v in similar.values() for e in v), key=lambda e: e["score"])
    font = next(f for f in load_catalog() if f["file"] == best["file"])
    for ch in FULL:
        if ch not in glyphs:
            glyphs[ch] = {**borrow_glyph(ch, font, metrics), "source": "borrowed"}
    boxes = sorted(d["box"] for d in found)
    gaps = [b[0] - (a[0] + a[2]) for a, b in zip(boxes, boxes[1:])]
    spacing = float(np.clip(np.median(gaps) / cap_px, 0, 0.5)) if gaps else 0.05
    return {
        "palette": extract_palette(img),
        "settings": {**metrics, "letterSpacing": spacing, "lineHeight": 1.2},
        "glyphs": glyphs,
        "similar": similar,
        "borrowedFrom": best["name"],
    }
