"""Image-to-font: trace letters from an image, borrow the rest from the closest bundled OFL font."""
import colorsys
import glob
import os

import cv2
import numpy as np
import potrace
from flask import Flask, jsonify, request, send_from_directory
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BYTES = 10 * 1024 * 1024
MIN_LETTERS = 5
MAX_SIDE = 1600
EM = 1000
REF_PX = 100  # reference fonts are measured at this em size
FEAT = 24
RECOG = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
PUNCT = ".,!?-:;'\"&()@"
MAX_DIST = 0.12  # reject shapes that match nothing well

app = Flask(__name__, static_folder=os.path.join(HERE, "static"))
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES


class UserError(Exception):
    pass


@app.errorhandler(UserError)
def _user_error(e):
    return jsonify(error=str(e)), 422


@app.errorhandler(413)
def _too_big(_):
    return jsonify(error="Image too large (10 MB max)."), 413


# ---------- shape features ----------

def feature(mask):
    """mask: 2D bool array cropped tight to the ink. Returns (24x24 vector, log aspect)."""
    h, w = mask.shape
    f = cv2.resize(mask.astype(np.float32), (FEAT, FEAT), interpolation=cv2.INTER_AREA)
    f = cv2.GaussianBlur(f, (3, 3), 0)
    return f.ravel(), float(np.log(w / h))


def stroke_width(mask):
    """Mean stroke thickness in px: 2*area/perimeter."""
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cs)
    return 2 * m.sum() / per if per else 0.0


def slant_deg(mask):
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    return float(np.degrees(np.arctan2(-m["mu11"], m["mu02"]))) if m["mu02"] else 0.0


# ---------- reference fonts ----------

class Ref:
    def __init__(self, path):
        self.name = os.path.basename(path)
        self.tt = TTFont(path)
        self.cmap = self.tt.getBestCmap()
        self.gs = self.tt.getGlyphSet()
        self.upem = self.tt["head"].unitsPerEm
        self.pil = ImageFont.truetype(path, REF_PX)
        self.info = {}  # ch -> dict(feat, asp, w, h, below, stroke, slant)
        for ch in RECOG:
            img = Image.new("L", (3 * REF_PX, 3 * REF_PX), 0)
            ImageDraw.Draw(img).text((REF_PX, 2 * REF_PX), ch, font=self.pil, fill=255, anchor="ls")
            a = np.array(img) > 127
            ys, xs = np.where(a)
            if not len(xs):
                continue
            m = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            f, asp = feature(m)
            self.info[ch] = dict(feat=f, asp=asp, w=m.shape[1], h=m.shape[0],
                                 below=int(ys.max() + 1 - 2 * REF_PX),
                                 stroke=stroke_width(m), slant=slant_deg(m))

    def draw(self, ch, tr, pen):
        """Draw glyph for ch through transform tr into pen."""
        g = self.cmap.get(ord(ch))
        if g is None:
            return False
        self.gs[g].draw(TransformPen(pen, tr))
        return True

    def advance(self, ch):
        g = self.cmap.get(ord(ch))
        return self.tt["hmtx"][g][0] if g else None


REFS = [Ref(p) for p in sorted(glob.glob(os.path.join(HERE, "fonts", "*.ttf")))]


# ---------- image analysis ----------

def load(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n" and data[:3] != b"\xff\xd8\xff":
        raise UserError("Only PNG or JPG images are accepted.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise UserError("Could not read that image.")
    s = MAX_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def candidates(img):
    """Candidate ink masks: plain Otsu, and a brighter-only cut (letter faces inside outlines/borders)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t1, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cands = [gray > t1]
    hi = gray[gray > t1]
    if hi.size > 100:
        t2, _ = cv2.threshold(hi.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cands.append(gray > t2)
        # colour cut: letter faces vs coloured outlines/borders (e.g. grey stone inside a green edge)
        sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
        t3, _ = cv2.threshold(sat[gray > t1].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cands += [(gray > t1) & (sat <= t3), (gray > t1) & (sat > t3)]
    out = []
    for ink in cands:
        if ink.mean() > 0.5:  # lettering is the minority colour
            ink = ~ink
        ink = ink.astype(np.uint8)
        k = max(3, int(max(ink.shape) / 400) | 1)  # close texture cracks
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)  # fill small holes
        for i in range(1, n):
            if st[i, 4] < 0.0005 * ink.size:
                ink[lab == i] = 1
        out.append(ink.astype(bool))
    return out


def segment(ink, split=0):
    """ink: bool mask -> list of glyphs: dict(mask, x0,y0,x1,y1).
    split=N cuts thin bridges (erode by height/N) between touching letters: label the eroded mask, grow labels back."""
    u8 = ink.astype(np.uint8)
    if split:
        k = max(3, ink.shape[0] // split)
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.erode(u8, ker), connectivity=8)
        lab = cv2.dilate(lab.astype(np.float32), ker).astype(np.int32) * u8  # shortcut: a bridge pixel goes to the higher label id
        st = np.array([[0, 0, 0, 0, 0]] + [[xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1, len(xs)]
                                          for i in range(1, n) for ys, xs in [np.nonzero(lab == i)]])
    else:
        n, lab, st, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    comps = [dict(ids=[i], x0=st[i, 0], y0=st[i, 1], x1=st[i, 0] + st[i, 2], y1=st[i, 1] + st[i, 3],
                  area=st[i, 4]) for i in range(1, n)]
    if not comps:
        return []
    # typical letter size = median of the 10 biggest pieces (robust to texture specks)
    big = np.median(sorted(c["area"] for c in comps)[-10:])
    comps = [c for c in comps if c["area"] > 0.02 * big]
    # attach dots (i, j) to the letter directly below them
    comps.sort(key=lambda c: c["area"])
    out = []
    for c in comps:
        if c["area"] < 0.2 * big:
            cx = (c["x0"] + c["x1"]) / 2
            h = c["y1"] - c["y0"]
            tgt = [o for o in comps if o is not c and o["area"] >= 0.2 * big and o["x0"] <= cx <= o["x1"]
                   and 0 <= o["y0"] - c["y1"] < h + 1 and o["y0"] >= c["y0"]
                   and c["area"] > 0.05 * big and 0.5 < (c["x1"] - c["x0"]) / h < 2]
            if tgt:
                t = min(tgt, key=lambda o: o["y0"])
                t["ids"] += c["ids"]
                t["x0"], t["y0"] = min(t["x0"], c["x0"]), min(t["y0"], c["y0"])
            continue
        out.append(c)
    for g in out:
        g["mask"] = np.isin(lab[g["y0"]:g["y1"], g["x0"]:g["x1"]], g["ids"])
    return out


_ALL = [(ch, ref, r["feat"], r["asp"]) for ref in REFS for ch, r in ref.info.items()]
_F = np.array([a[2] for a in _ALL])
_ASP = np.array([a[3] for a in _ALL])
_CAPS = np.array([a[0].isupper() or a[0].isdigit() for a in _ALL])


def recognise(glyphs):
    """Label each glyph by nearest reference shape across all fonts. Returns the best glyph per character."""
    hs = np.array([g["y1"] - g["y0"] for g in glyphs], float)
    # all letters the same height -> all-caps/digits text, so don't guess lowercase
    caps_only = len(hs) >= 4 and np.mean(np.abs(hs - np.median(hs)) < 0.06 * np.median(hs)) >= 0.8
    for g in glyphs:
        f, asp = feature(g["mask"])
        d = np.mean((_F - f) ** 2, axis=1) + 0.02 * (_ASP - asp) ** 2
        if caps_only:
            d = np.where(_CAPS, d, 9.0)
        i = int(np.argmin(d))
        g["d"], g["ch"], g["ref"] = float(d[i]), _ALL[i][0], _ALL[i][1]
    uniq = {}
    for g in glyphs:
        if g["d"] < MAX_DIST and (g["ch"] not in uniq or g["d"] < uniq[g["ch"]]["d"]):
            uniq[g["ch"]] = g
    return list(uniq.values())


def silhouette(img, fallback):
    """Everything that differs from the background colour (median of the image border), incl. outlines."""
    edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    bg = np.median(edge, axis=0)
    sil = np.linalg.norm(img.astype(np.float32) - bg, axis=2) > 70
    sil = cv2.morphologyEx(sil.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    return sil | fallback


def grow_to_silhouette(sil, glyphs):
    """Glyphs found on a 'face' cut miss the outline/edge. Give each its share of the full silhouette:
    every silhouette pixel near a glyph goes to its nearest glyph."""
    from scipy.ndimage import distance_transform_edt
    lab = np.zeros(sil.shape, np.int32)
    for i, g in enumerate(glyphs, 1):
        lab[g["y0"]:g["y1"], g["x0"]:g["x1"]][g["mask"]] = i
    dist, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)
    near = lab[iy, ix]
    reach = 0.07 * np.median([g["y1"] - g["y0"] for g in glyphs])
    for i, g in enumerate(glyphs, 1):
        reg = sil & ((near == i) | (lab == i)) & ((dist <= reach) | (lab == i))
        ys, xs = np.nonzero(reg)
        g["x0"], g["x1"], g["y0"], g["y1"] = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        g["mask"] = reg[g["y0"]:g["y1"], g["x0"]:g["x1"]]


def closest_font(glyphs):
    def cost(ref):
        return sum(np.mean((feature(g["mask"])[0] - ref.info[g["ch"]]["feat"]) ** 2)
                   for g in glyphs if g["ch"] in ref.info)
    return min(REFS, key=cost)


def glyph_path(mask, S, base_y, dx):
    """Trace a glyph mask into smooth Bezier outlines (potrace, corners kept sharp).
    Returns an SVG path in em units, y-down with the baseline at 0."""
    up = 4
    h = mask.shape[0]
    m = cv2.copyMakeBorder(mask.astype(np.uint8) * 255, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    m = cv2.resize(m, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    # texture chews the edge: a big median filter removes wiggles but keeps corners; a light blur rounds the rest
    r = max(1, int(h * up / 28)) | 1
    m = cv2.medianBlur(m, r)
    m = cv2.GaussianBlur(m, (0, 0), up * max(0.6, h / 110))
    m = (m > 127).astype(np.uint8)
    # drop texture specks and tiny holes, keep real counters
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    area = m.sum()
    for i in range(1, n):
        if st[i, 4] < 0.003 * area:
            m[lab == i] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    for i in range(1, n):
        if st[i, 4] < 0.01 * area:
            m[lab == i] = 1
    k = (EM / REF_PX) / S / up
    P = lambda p: f"{round(p.x * k - 2 * up * k + dx, 1)} {round(p.y * k - 2 * up * k - base_y * (EM / REF_PX) / S, 1)}"
    d = []
    for c in potrace.Bitmap(m == 0).trace(turdsize=0, alphamax=1.0, opticurve=True, opttolerance=0.4 + h * up / 400):
        d.append("M" + P(c.start_point))
        for sg in c.segments:
            d.append(f"L{P(sg.c)}L{P(sg.end_point)}" if sg.is_corner else
                     f"C{P(sg.c1)} {P(sg.c2)} {P(sg.end_point)}")
        d.append("Z")
    return "".join(d)


def palette(img, ink):
    """Distinct colours of the image: k-means in Lab, near-identical clusters merged, accents kept."""
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    k = min(14, len(np.unique(lab, axis=0)))
    km = KMeans(k, n_init=3, random_state=0).fit(lab)
    cnt = np.bincount(km.labels_, minlength=k)
    kept = []  # (lab, count), biggest first; a cluster within dE 12 of a kept one is absorbed
    for i in np.argsort(-cnt):
        c = km.cluster_centers_[i]
        for j, (kc, kn) in enumerate(kept):
            if np.linalg.norm(c - kc) < 12:
                kept[j] = ((kc * kn + c * cnt[i]) / (kn + cnt[i]), kn + cnt[i])
                break
        else:
            kept.append((c, cnt[i]))
    kept = [c for c, n in kept if n > 0.003 * cnt.sum()]
    pick = kept[:1]  # then greedily add the colour farthest from those picked, so small accents survive
    while len(pick) < min(7, len(kept)):
        pick.append(max((c for c in kept if not any(c is p for p in pick)),
                        key=lambda c: min(np.linalg.norm(c - p) for p in pick)))
    kept = pick

    def hx(lab_c):
        rgb = cv2.cvtColor(np.array([[lab_c]], np.float32), cv2.COLOR_Lab2BGR)[0, 0][::-1]
        return "#%02x%02x%02x" % tuple(int(round(float(np.clip(v, 0, 1)) * 255)) for v in rgb)

    def variant(c, dl):  # None when it would just duplicate another palette colour
        v = np.array([np.clip(c[0] + dl, 0, 100), c[1], c[2]], np.float32)
        return None if min(np.linalg.norm(v - o) for o in kept) < 12 else hx(v)

    return [dict(hex=hx(c), light=variant(c, 20), dark=variant(c, -20)) for c in kept]


def is_textured(img, ink):
    """Stone, grunge, gradients: fill colour varies a lot inside the letters, so traced edges can't be trusted."""
    core = cv2.erode(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return bool(core.sum() > 100 and gray[core].std() > 20)


def fit_ref_glyph(ref, ch, g, k, base, dx):
    """Clean outline: the closest font's glyph stretched into the box of the letter found in the image.
    k = em units per image px; base = baseline y inside the glyph's mask crop."""
    bp = BoundsPen(ref.gs)
    if not ref.draw(ch, (1, 0, 0, 1, 0, 0), bp) or bp.bounds is None:
        return None
    xmin, ymin, xmax, ymax = bp.bounds
    top, bot = -base * k, ((g["y1"] - g["y0"]) - base) * k  # y-down em units
    a = (g["x1"] - g["x0"]) * k / (xmax - xmin)
    c = (bot - top) / (ymax - ymin)
    sp = SVGPathPen(ref.gs)
    ref.draw(ch, (a, 0, 0, -c, dx - xmin * a, top + c * ymax), sp)
    return sp.getCommands()


def build(data):
    img = load(data)
    best = None
    for ink in candidates(img):
        for split in (0, 80, 35):
            glyphs = segment(ink, split)
            uniq = recognise(glyphs) if glyphs else []
            if best is None or len(uniq) > len(best[2]):
                best = (ink, glyphs, uniq)
    ink, glyphs, uniq = best
    grow_to_silhouette(silhouette(img, ink), glyphs)
    if len(uniq) < MIN_LETTERS:
        raise UserError(f"Found only {len(uniq)} usable letters (need {MIN_LETTERS}). "
                        "Try a cleaner, higher-contrast image with the lettering clearly separated.")
    ref = closest_font(uniq)
    uniq = [g for g in uniq if g["ch"] in ref.info]
    if len(uniq) < MIN_LETTERS:
        raise UserError("Too few letters could be matched. Try a cleaner image.")

    # size calibration: image px per reference em, plus relative width / stroke / slant
    S = float(np.median([g["mask"].shape[0] / ref.info[g["ch"]]["h"] * 1.0 for g in uniq]))
    wratio = float(np.median([g["mask"].shape[1] / (ref.info[g["ch"]]["w"] * S) for g in uniq]))
    stroke_img = float(np.median([stroke_width(g["mask"]) for g in uniq]))
    stroke_ref = float(np.median([ref.info[g["ch"]]["stroke"] * S for g in uniq]))
    # per-letter difference vs the reference (a single letter's skew mixes shape and slant), median is robust
    slant_diff = float(np.median([slant_deg(g["mask"]) - ref.info[g["ch"]]["slant"] for g in uniq]))
    k = (EM / REF_PX) / S  # em units per image px

    # letter spacing from neighbours on the same line
    ordered = sorted([g for g in glyphs if g["d"] < MAX_DIST], key=lambda g: g["x0"])
    mw = np.median([g["x1"] - g["x0"] for g in ordered])
    gaps, bases = [], []
    for g in ordered:
        g["base"] = g["y1"] - ref.info[g["ch"]]["below"] * S if g["ch"] in ref.info else g["y1"]
        bases.append(g["base"])
    for a, b in zip(ordered, ordered[1:]):
        gap = b["x0"] - a["x1"]
        if abs(a["base"] - b["base"]) < 0.5 * mw and 0 <= gap < 0.6 * mw:
            gaps.append(gap)
    gap_u = float(np.median(gaps)) * k if gaps else 0.05 * EM
    bases = sorted(bases)
    lines = [b for i, b in enumerate(bases) if i == 0 or b - bases[i - 1] > mw]
    line_h = float(np.median(np.diff(lines))) * k / EM if len(lines) > 1 else 1.2

    textured = is_textured(img, ink)
    out = {}
    for g in uniq:
        ch = g["ch"]
        # baseline in mask coords: bottom edge minus how far the reference glyph dips below its baseline
        base = (g["y1"] - g["y0"]) - ref.info[ch]["below"] * S
        adv = round((g["x1"] - g["x0"]) * k + gap_u, 1)
        d = fit_ref_glyph(ref, ch, g, k, base, gap_u / 2) if textured else None
        out[ch] = dict(d=d, adv=adv, traced=False, fitted=True) if d else             dict(d=glyph_path(g["mask"], S, base, gap_u / 2), adv=adv, traced=True)

    # borrow everything else from the closest font, matched on width, slant and (via stroke) weight
    tan_d = float(np.tan(np.radians(slant_diff)))
    kr = EM / ref.upem
    tr0 = (wratio * kr, 0, tan_d * kr, -kr, 0, 0)
    for ch in RECOG + PUNCT:
        if ch in out:
            continue
        bp = BoundsPen(ref.gs)
        if not ref.draw(ch, tr0, bp) or bp.bounds is None:
            continue
        xmin, _, xmax, _ = bp.bounds
        dx = gap_u / 2 - xmin
        sp = SVGPathPen(ref.gs)
        ref.draw(ch, (tr0[0], 0, tr0[2], tr0[3], dx, 0), sp)
        out[ch] = dict(d=sp.getCommands(), adv=round(xmax - xmin + gap_u, 1), traced=False)
    out[" "] = dict(d="", adv=round(0.3 * EM, 1), traced=False)

    stroke_u = stroke_img * k
    weight = "Light" if stroke_u < 70 else "Regular" if stroke_u < 110 else "Bold"
    return dict(
        em=EM,
        glyphs=out,
        embolden=round(max(0.0, (stroke_img - stroke_ref) * k), 1),  # stroke added to borrowed glyphs
        palette=palette(img, ink),
        ink=_mean_color(img, ink),
        bg=_mean_color(img, ~ink),
        settings=dict(weight=weight, strokeUnits=round(stroke_u, 1), slantDeg=round(slant_diff - float(ref.tt['post'].italicAngle), 1),
                      letterSpacing=round(gap_u / EM, 3), lineHeight=round(line_h, 2)),
        borrowedFrom=os.path.splitext(ref.name)[0],
        tracedCount=len(uniq),
    )


def _mean_color(img, m):
    r, g, b = img[m][:, ::-1].mean(0) if m.any() else (0, 0, 0)
    return "#%02x%02x%02x" % (int(r), int(g), int(b))


@app.post("/api/analyze")
def analyze():
    f = request.files.get("image")
    if not f:
        raise UserError("No image uploaded.")
    return jsonify(build(f.read()))


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


if __name__ == "__main__":
    app.run(port=5000)
