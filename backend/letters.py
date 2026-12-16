"""Find letters in an image and recognise them by template matching against bundled fonts."""
import functools
import glob
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
N = 24  # template side


def _norm(mask: np.ndarray) -> np.ndarray:
    return cv2.resize(mask, (N, N), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


@functools.lru_cache(maxsize=1)
def _refs():
    """Per font and char: stretched template, aspect (w/h), height relative to the font's tallest char."""
    feats, chars = [], []
    for path in sorted(glob.glob(os.path.join(FONT_DIR, "*.ttf"))):
        font = ImageFont.truetype(path, 96)
        rows = []
        for ch in ALPHABET:
            img = Image.new("L", (240, 240), 0)
            ImageDraw.Draw(img).text((40, 30), ch, font=font, fill=255)
            m = np.array(img)
            ys, xs = np.nonzero(m > 127)
            if len(ys) == 0:
                continue
            crop = (m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 127).astype(np.uint8) * 255
            rows.append((ch, crop))
        top = max(c.shape[0] for _, c in rows)
        for ch, c in rows:
            feats.append((_norm(c), c.shape[1] / c.shape[0], c.shape[0] / top))
            chars.append(ch)
    return np.stack([f[0] for f in feats]), np.array([f[1] for f in feats]), np.array([f[2] for f in feats]), chars


def _recognise(crop, rel_h):
    tpl, asp, rh, chars = _refs()
    q = _norm(crop)
    inter = np.minimum(tpl, q).sum((1, 2))
    union = np.maximum(tpl, q).sum((1, 2))
    cost = (1 - inter / union) + 0.5 * np.abs(np.log(asp / (crop.shape[1] / crop.shape[0]))) + 0.4 * np.abs(rh - rel_h)
    i = int(np.argmin(cost))
    return chars[i], float(cost[i])


def _ink(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.bitwise_not(bw) if (bw > 0).mean() > 0.5 else bw  # ink is the minority


def scan_letters(img: np.ndarray, max_cost: float = 0.75) -> list[dict]:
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
    top = max(c["box"][3] for c in big)
    best = {}
    for c in sorted(big, key=lambda c: c["box"][0]):
        x, y, w, h = c["box"]
        mask = (np.isin(lab[y:y + h, x:x + w], c["ids"]) * 255).astype(np.uint8)
        ch, cost = _recognise(mask, h / top)
        if cost > max_cost:
            continue
        if ch not in best or w * h > best[ch]["box"][2] * best[ch]["box"][3]:
            best[ch] = dict(char=ch, mask=mask, box=(int(x), int(y), int(w), int(h)), cost=cost)
    return sorted(best.values(), key=lambda d: d["box"][0])


def find_letters(img: np.ndarray) -> dict[str, np.ndarray]:
    return {d["char"]: d["mask"] for d in scan_letters(img)}
