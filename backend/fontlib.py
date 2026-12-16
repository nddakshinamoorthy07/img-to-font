import functools
import json
import math
import os

import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from backend.letters import ALPHABET, FONT_DIR
from backend.tracing import measure

CAP = 700  # cap height in glyph units; baseline at y=0, y-down
FULL = ALPHABET + ".,!?-'\""
SAMPLE = "HAMBURGEFONTS"
SCALES = {"weight": 0.3, "slant": 15.0, "width": 0.5}


def _masks(path):
    font = ImageFont.truetype(path, 120)
    out = {}
    for ch in SAMPLE:
        img = Image.new("L", (300, 300), 0)
        ImageDraw.Draw(img).text((40, 30), ch, font=font, fill=255)
        m = np.array(img) > 127
        ys, xs = np.nonzero(m)
        out[ch] = (m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8)
    return out


@functools.lru_cache(maxsize=1)
def load_catalog() -> list[dict]:
    cats = json.load(open(os.path.join(FONT_DIR, "categories.json")))
    return [{"name": n, "file": f, "category": c, "metrics": measure(_masks(os.path.join(FONT_DIR, f)))}
            for f, (n, c) in sorted(cats.items())]


def _score(a, b):
    return 1 / (1 + math.sqrt(sum(((a[k] - b[k]) / s) ** 2 for k, s in SCALES.items())))


def rank_similar(metrics: dict) -> dict[str, list[dict]]:
    out = {}
    for f in load_catalog():
        out.setdefault(f["category"], []).append(
            {"name": f["name"], "file": f["file"], "score": _score(metrics, f["metrics"])})
    return {c: sorted(v, key=lambda e: -e["score"]) for c, v in out.items()}


@functools.lru_cache(maxsize=None)
def _ttfont(file):
    return TTFont(os.path.join(FONT_DIR, file))


def borrow_glyph(char: str, font: dict, metrics: dict) -> dict:
    """Outline of `char` from `font`, scaled to CAP, x-scaled to the target width and sheared to the target slant."""
    tt = _ttfont(font["file"])
    gs, cmap = tt.getGlyphSet(), tt.getBestCmap()
    name = cmap[ord(char)]
    bp = BoundsPen(gs)
    gs["H"].draw(bp) if "H" in gs else None
    k = CAP / (bp.bounds[3] if bp.bounds else tt["head"].unitsPerEm * 0.7)
    kx = k * min(1.6, max(0.6, metrics["width"] / font["metrics"]["width"]))
    t = math.tan(math.radians(metrics["slant"] - font["metrics"]["slant"]))
    pen = SVGPathPen(gs, ntos=lambda v: "%.1f" % v)
    gs[name].draw(TransformPen(pen, (kx, 0, k * t, -k, 0, 0)))
    return {"path": pen.getCommands(), "advance": gs[name].width * kx}
