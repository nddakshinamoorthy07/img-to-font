import colorsys
import numpy as np
from backend.palette import extract_palette


def lum(h):
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return colorsys.rgb_to_hls(r, g, b)[1]


def solid(*bgr_blocks):
    return np.vstack([np.full((50, 100, 3), c, np.uint8) for c in bgr_blocks])


def test_two_flat_colours():
    p = extract_palette(solid((0, 0, 255), (255, 0, 0)), n=2)
    assert {e["hex"] for e in p} == {"#ff0000", "#0000ff"}


def test_variants_lighter_and_darker():
    e = extract_palette(solid((128, 128, 128)), n=1)[0]
    assert lum(e["light"]) > lum(e["hex"]) > lum(e["dark"])


def test_n_capped_by_distinct_colours():
    assert len(extract_palette(solid((10, 20, 30)), n=5)) == 1


def test_ordered_by_share():
    img = np.vstack([solid((0, 0, 255)), solid((0, 0, 255)), solid((255, 0, 0))])
    assert extract_palette(img, n=2)[0]["hex"] == "#ff0000"
