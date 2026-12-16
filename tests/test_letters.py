import os
import numpy as np
import pytest
from PIL import Image, ImageDraw
from backend.limits import validate_upload
from backend.letters import find_letters
from tests.conftest import render, to_bytes, TEXT


def letters(png):
    return find_letters(validate_upload(png))


def test_finds_most_letters(lettering_png):
    found = letters(lettering_png)
    assert set(found) <= set(TEXT) and len(found) >= 8


def test_dark_background(lettering_png, dark_png):
    a, b = set(letters(lettering_png)), set(letters(dark_png))
    assert len(a ^ b) <= 2 and len(b) >= 8


def test_blank_image_returns_empty(blank_png):
    assert letters(blank_png) == {}


def test_no_duplicate_keys_keeps_largest():
    img = Image.new("RGB", (900, 400), "white")
    from PIL import ImageFont
    from tests.conftest import FONTS
    f = lambda s: ImageFont.truetype(os.path.join(FONTS, "Lato-Bold.ttf"), s)
    d = ImageDraw.Draw(img)
    d.text((20, 20), "A", font=f(80), fill="black")
    d.text((300, 20), "A", font=f(300), fill="black")
    found = letters(to_bytes(img))
    assert list(found) == ["A"] and found["A"].shape[0] > 150


@pytest.mark.skipif(not os.path.exists("C:/Windows/Fonts/arial.ttf"), reason="needs arial")
def test_unbundled_font_mostly_recognised():
    from PIL import ImageFont
    img = Image.new("RGB", (1900, 300), "white")
    ImageDraw.Draw(img).text((30, 40), TEXT, font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 140), fill="black")
    found = letters(to_bytes(img))
    assert len(set(found) & set(TEXT)) >= 8
