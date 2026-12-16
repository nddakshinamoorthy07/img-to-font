"""Recognition accuracy on fonts NOT bundled. Run: .venv/Scripts/python scripts/eval_accuracy.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import difflib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from backend.letters import scan_letters

FONTS = ["arial", "arialbd", "times", "timesbd", "georgia", "verdana", "tahoma", "comic", "impact", "cour", "calibri", "segoeui", "trebuc", "consola", "cambria", "ariblk"]
TEXTS = ["Hello World Fonts", "QUICK brown Fox", "Jumps Over 2024", "bdpqgy THE lazy"]

def run():
    tot = ok = wrong = 0
    per = {}
    for f in FONTS:
        p = f"C:/Windows/Fonts/{f}.ttf"
        if not os.path.exists(p): continue
        fo = ImageFont.truetype(p, 130)
        fok = ftot = 0
        for t in TEXTS:
            img = Image.new("RGB", (1700, 260), "white")
            ImageDraw.Draw(img).text((30, 40), t, font=fo, fill="black")
            got = "".join(d["char"] for d in scan_letters(np.array(img)[:, :, ::-1].copy(), dedupe=False))
            truth = t.replace(" ", "")
            m = sum(b.size for b in difflib.SequenceMatcher(None, truth, got).get_matching_blocks())
            ftot += len(truth); fok += m; ok += m; wrong += len(got) - m; tot += len(truth)
            if os.environ.get('SHOW'): print(f, truth, '->', got)
        per[f] = (fok, ftot)
    print(" ".join(f"{k}:{a}/{b}" for k, (a, b) in per.items()))
    print(f"recall {ok/tot:.2f} (correct/expected chars)  precision {ok/max(1,ok+wrong):.2f}  wrong {wrong}")

run()
