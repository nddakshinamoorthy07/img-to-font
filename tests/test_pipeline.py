"""Render known text with a font NOT bundled, check the pipeline recovers most letters. Run: python tests/test_pipeline.py"""
import io, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image, ImageDraw, ImageFont
import app as A

def png(text, font="C:/Windows/Fonts/arial.ttf", size=120):
    img = Image.new("RGB", (1500, 260), "#f4ead5")
    ImageDraw.Draw(img).text((30, 40), text, font=ImageFont.truetype(font, size), fill="#2a4d8f")
    b = io.BytesIO(); img.save(b, "PNG"); return b.getvalue()

c = A.app.test_client()
r = c.post("/api/analyze", data={"image": (io.BytesIO(png("Hello World Fonts 123")), "a.png")})
j = r.get_json(); print(r.status_code, {k: j[k] for k in ("settings", "borrowedFrom", "tracedCount", "ink", "bg")} if r.status_code == 200 else j)
assert r.status_code == 200 and j["tracedCount"] >= 8
traced = sorted(k for k, g in j["glyphs"].items() if g["traced"]); print("traced:", "".join(traced))
assert len(j["glyphs"]) > 60 and j["glyphs"]["z"]["d"]
# bad inputs fail clearly
assert c.post("/api/analyze", data={"image": (io.BytesIO(b"nope"), "a.png")}).status_code == 422
assert c.post("/api/analyze", data={"image": (io.BytesIO(png(".")), "a.png")}).status_code == 422
print("ok")
