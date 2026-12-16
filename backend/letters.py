"""Find letters in an image and recognise them by template matching against bundled fonts."""
import functools
import glob
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
N = 32  # template side


def _norm(mask: np.ndarray) -> np.ndarray:
    t = cv2.resize(mask, (N, N), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return cv2.GaussianBlur(t, (0, 0), 1.2)


def _tight(m):
    ys, xs = np.nonzero(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _variants(crop):
    """Thinner / bolder / slanted copies so a reference letter also matches other weights and italics."""
    h, w = crop.shape
    k = max(1, round(h * 0.05))
    kern = np.ones((k, k), np.uint8)
    weights = [crop, cv2.erode(crop, kern), cv2.dilate(crop, kern)]
    out = []
    for m in weights:
        if m.max() == 0:
            continue
        out.append(m)
        for sh in (-0.2, 0.2):
            pad = int(h * 0.25)
            big = np.pad(m, ((0, 0), (pad, pad)))
            M = np.float32([[1, sh, -sh * h if sh > 0 else 0], [0, 1, 0]])
            out.append(_tight(cv2.warpAffine(big, M, (big.shape[1], h), flags=cv2.INTER_LINEAR)))
    return out


@functools.lru_cache(maxsize=1)
def _refs():
    """Per font, char and weight/slant variant: stretched template, aspect (w/h), height relative to the font's tallest char."""
    feats, chars = [], []
    for path in sorted(glob.glob(os.path.join(FONT_DIR, "*.ttf"))):
        font = ImageFont.truetype(path, 96)
        rows = {}
        for ch in ALPHABET:
            img = Image.new("L", (260, 300), 0)
            ImageDraw.Draw(img).text((40, 200), ch, font=font, fill=255, anchor="ls")
            m = np.array(img) > 127
            if m.any():
                ys = np.nonzero(m.any(1))[0]
                rows[ch] = (_tight(m.astype(np.uint8) * 255), 200 - ys.min(), ys.max() + 1 - 200)
        cap = rows["H"][1]  # top of H above the baseline = cap height
        for ch, (c, up, down) in rows.items():
            for v in _variants(c):
                feats.append((_norm(v), v.shape[1] / v.shape[0], up / cap, down / cap))
                chars.append(ch)
    return (np.stack([f[0] for f in feats]), np.array([f[1] for f in feats]),
            np.array([f[2] for f in feats]), np.array([f[3] for f in feats]), chars)


def _recognise(crop, up, down):
    """up/down: top and bottom of the letter relative to its line's baseline, in cap heights."""
    tpl, asp, rup, rdown, chars = _refs()
    q = _norm(crop)
    inter = np.minimum(tpl, q).sum((1, 2))
    union = np.maximum(tpl, q).sum((1, 2))
    cost = (1 - inter / union) + 0.5 * np.abs(np.log(asp / (crop.shape[1] / crop.shape[0]))) + 0.8 * np.abs(rup - up) + 0.8 * np.abs(rdown - down)
    i = int(np.argmin(cost))
    return chars[i], float(cost[i])


def _ink(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.bitwise_not(bw) if (bw > 0).mean() > 0.5 else bw  # ink is the minority


def _lines(comps):
    """Group letters into text lines by vertical position; -> list of (members, baseline_px, cap_px)."""
    med = float(np.median([c["box"][3] for c in comps]))
    out = []
    for c in sorted(comps, key=lambda c: c["box"][1] + c["box"][3] / 2):
        mid = c["box"][1] + c["box"][3] / 2
        if out and abs(mid - np.mean([m["box"][1] + m["box"][3] / 2 for m in out[-1]])) < 0.7 * med:
            out[-1].append(c)
        else:
            out.append([c])
    res = []
    for line in out:
        bottoms = np.array([c["box"][1] + c["box"][3] for c in line], float)
        base = float(np.percentile(bottoms, 35))
        ups = np.array([base - c["box"][1] for c in line])
        res.append((line, base, max(float(np.percentile(ups, 85)), 1.0)))
    return res


def scan_letters(img: np.ndarray, max_cost: float = 0.75, dedupe: bool = True) -> list[dict]:
    """-> [{char, mask, box (x, y, w, h), cost}], left to right. One entry per char (largest wins)."""
    bw = _ink(img)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    area_min = 0.0002 * bw.size
    comps = [dict(box=list(st[i, :4]), ids=[i]) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= area_min]
    if not comps:
        return []
    max_h = max(c["box"][3] for c in comps)
    big = [c for c in comps if c["box"][3] >= 0.35 * max_h]
    for c in comps:  # attach i-dots, j-dots, !-dots etc. to the letter they sit over
        if c in big:
            continue
        x, y, w, h = c["box"]
        for b in big:
            bx, by, bw_, bh = b["box"]
            if min(x + w, bx + bw_) - max(x, bx) >= 0.5 * w:
                nx, ny = min(x, bx), min(y, by)
                b["box"] = [nx, ny, max(x + w, bx + bw_) - nx, max(y + h, by + bh) - ny]
                b["ids"] += c["ids"]
                break
    big = [c for c in big if c["box"][3] >= 0.35 * max_h]
    best, allr = {}, []
    for line, base, cap in _lines(big):
        for c in sorted(line, key=lambda c: c["box"][0]):
            x, y, w, h = c["box"]
            mask = (np.isin(lab[y:y + h, x:x + w], c["ids"]) * 255).astype(np.uint8)
            ch, cost = _recognise(mask, (base - y) / cap, (y + h - base) / cap)
            if cost > max_cost:
                continue
            d = dict(char=ch, mask=mask, box=(int(x), int(y), int(w), int(h)), cost=cost)
            allr.append(d)
            if ch not in best or w * h > best[ch]["box"][2] * best[ch]["box"][3]:
                best[ch] = d
    if not dedupe:
        return sorted(allr, key=lambda d: d["box"][0])
    return sorted(best.values(), key=lambda d: d["box"][0])


def find_letters(img: np.ndarray) -> dict[str, np.ndarray]:
    return {d["char"]: d["mask"] for d in scan_letters(img)}
