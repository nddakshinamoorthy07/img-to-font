import cv2
import numpy as np
import potrace

EM = 1000
BEARING = 60


def trace_glyph(mask: np.ndarray, scale: float | None = None, y_offset: float = 0.0) -> dict:
    """Mask (255 = ink, tight crop) -> SVG path d, y-down.
    Default: scaled so the glyph is EM tall, top at y=0. With `scale` (units per px) and `y_offset`
    (px from the baseline to the mask's top edge, negative = above), glyphs share one baseline at y=0."""
    h, w = mask.shape
    s = EM / h if scale is None else scale
    padded = np.pad(mask > 0, 2)  # keep ink off the border; potracer treats False (dark) as ink, hence the ~ below
    f = lambda p: "%.1f %.1f" % ((p.x - 2) * s, (p.y - 2 + y_offset) * s)
    d = []
    for curve in potrace.Bitmap(~padded).trace(turdsize=2):
        d.append("M" + f(curve.start_point))
        for seg in curve.segments:
            if seg.is_corner:
                d.append("L" + f(seg.c) + " L" + f(seg.end_point))
            else:
                d.append("C" + f(seg.c1) + " " + f(seg.c2) + " " + f(seg.end_point))
        d.append("Z")
    return {"path": " ".join(d), "advance": w * s + 2 * BEARING}


def _slant(mask):
    ys, xs = np.nonzero(mask)
    var_y = ys.var()
    return 0.0 if var_y == 0 else float(np.degrees(np.arctan(-np.cov(xs, ys)[0, 1] / var_y)))


def measure(masks: dict[str, np.ndarray]) -> dict:
    ms = [m > 0 for m in masks.values()]
    return {
        "weight": float(np.mean([m.mean() for m in ms])),
        "slant": float(np.median([_slant(m) for m in ms])),
        "width": float(np.mean([m.shape[1] / m.shape[0] for m in ms])),
    }
