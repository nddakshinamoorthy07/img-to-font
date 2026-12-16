import colorsys

import numpy as np
from sklearn.cluster import KMeans


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(int(round(max(0, min(255, c)))) for c in rgb)


def _shift(rgb, d):
    h, l, s = colorsys.rgb_to_hls(*(c / 255 for c in rgb))
    return _hex(tuple(255 * c for c in colorsys.hls_to_rgb(h, max(0, min(1, l + d)), s)))


def extract_palette(img: np.ndarray, n: int = 5) -> list[dict]:
    px = img.reshape(-1, 3)[:, ::-1].astype(np.float32)  # BGR -> RGB
    if len(px) > 10000:
        px = px[np.random.default_rng(0).choice(len(px), 10000, replace=False)]
    distinct = len(np.unique(px, axis=0))
    k = max(1, min(n, distinct))
    km = KMeans(k, n_init=4, random_state=0).fit(px)
    share = np.bincount(km.labels_, minlength=k)
    out = []
    for i in np.argsort(-share):
        c = km.cluster_centers_[i]
        out.append({"hex": _hex(c), "light": _shift(c, 0.2), "dark": _shift(c, -0.2)})
    return out
