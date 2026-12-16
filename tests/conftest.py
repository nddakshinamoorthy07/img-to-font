import io, os, sys
import pytest
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FONTS = os.path.join(ROOT, "backend", "fonts")
TEXT = "HAMBURGEFONTS"


def render(text=TEXT, font="Lato-Bold.ttf", size=140, fg="#222222", bg="#f5f0e6", mode="RGB", w=1900, h=300):
    img = Image.new("RGB", (w, h), bg)
    ImageDraw.Draw(img).text((30, 40), text, font=ImageFont.truetype(os.path.join(FONTS, font), size), fill=fg)
    if mode == "RGBA":
        img = img.convert("RGBA")
    elif mode == "L":
        img = img.convert("L")
    return img


def to_bytes(img, fmt="PNG"):
    b = io.BytesIO()
    img.save(b, fmt)
    return b.getvalue()


@pytest.fixture
def lettering_png():
    return to_bytes(render())


@pytest.fixture
def dark_png():
    return to_bytes(render(fg="#f0f0f0", bg="#101018"))


@pytest.fixture
def blank_png():
    return to_bytes(Image.new("RGB", (800, 300), "#ffffff"))
