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

from backend.letters import ALPHABET, FONT_DIR, _norm, _tight
from backend.tracing import measure

CAP = 700  # cap height in glyph units; baseline at y=0, y-down
FULL = ALPHABET + ".,!?-'\""
SAMPLE = "HAMBURGEFONTS"
SAMPLE_CHARS = ALPHABET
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


@functools.lru_cache(maxsize=None)
def _templates(file):
    """char -> (stretched blurred template, aspect w/h) for a bundled font."""
    font = ImageFont.truetype(os.path.join(FONT_DIR, file), 96)
    out = {}
    for ch in SAMPLE_CHARS:
        img = Image.new("L", (260, 300), 0)
        ImageDraw.Draw(img).text((40, 200), ch, font=font, fill=255, anchor="ls")
        m = np.array(img) > 127
        if m.any():
            c = _tight(m.astype(np.uint8) * 255)
            out[ch] = (_norm(c), c.shape[1] / c.shape[0])
    return out


def _shape_score(masks, file):
    """Mean letter-shape similarity (0..1) between the image's letters and the same letters in a font."""
    tpl, sims = _templates(file), []
    for ch, m in masks.items():
        if ch not in tpl:
            continue
        t, asp = tpl[ch]
        q = _norm(m)
        iou = np.minimum(t, q).sum() / max(np.maximum(t, q).sum(), 1e-6)
        sims.append(max(0.0, iou - 0.5 * abs(math.log(asp / (m.shape[1] / m.shape[0])))))
    return float(np.mean(sims)) if sims else None


def rank_similar(metrics: dict, masks: dict | None = None) -> dict[str, list[dict]]:
    """Per category, fonts best first. With `masks` (the image's letters) ranking is mostly letter-shape; else metrics only."""
    out = {}
    for f in load_catalog():
        score = _score(metrics, f["metrics"])
        shape = _shape_score(masks, f["file"]) if masks else None
        if shape is not None:
            score = 0.75 * shape + 0.25 * score
        out.setdefault(f["category"], []).append({"name": f["name"], "file": f["file"], "score": float(score)})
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
