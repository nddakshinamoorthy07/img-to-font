import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
from backend.tracing import trace_glyph, measure
from tests.conftest import FONTS


def glyph_mask(ch, font):
    f = ImageFont.truetype(os.path.join(FONTS, font), 200)
    img = Image.new("L", (300, 300), 0)
    ImageDraw.Draw(img).text((40, 20), ch, font=f, fill=255)
    m = np.array(img) > 127
    ys, xs = np.nonzero(m)
    return (m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8)


def coords(path):
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", path)]
    return nums[0::2], nums[1::2]


def test_trace_square():
    g = trace_glyph(np.full((80, 80), 255, np.uint8))
    assert g["path"].startswith("M") and "Z" in g["path"] and g["advance"] > 0


def test_trace_height_normalised():
    for h in (50, 400):
        g = trace_glyph(np.full((h, h // 2), 255, np.uint8))
        _, ys = coords(g["path"])
        assert 990 <= max(ys) <= 1010 and min(ys) >= -10


def test_measure_slant_sign():
    up = measure({"I": glyph_mask("I", "Lato-Regular.ttf")})["slant"]
    it = measure({"I": glyph_mask("I", "Lato-Italic.ttf")})["slant"]
    assert it > 5 and abs(up) < 3


def test_measure_weight_order():
    bold = measure({"H": glyph_mask("H", "Lato-Bold.ttf")})["weight"]
    reg = measure({"H": glyph_mask("H", "Lato-Regular.ttf")})["weight"]
    assert bold > reg
