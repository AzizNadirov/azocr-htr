"""Pictures for reviewing drafts: python labeling/show_page.py OUT_DIR DRAFTS_DIR PAGE...

PAGE_1.png, PAGE_2.png, PAGE_3.png  parts of the page at 2x with numbered boxes and rulers in page pixels
PAGE_plain_N.png                    the same parts without boxes
PAGE_lines_N.png                    each box cropped, with its draft text underneath
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from azocr.detect import crop_quad
from azocr.drafts import parse

ROOT = Path(__file__).resolve().parent.parent
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
COLORS = {"text": "#0050ff", "title": "#d00000", "formula": "#9000c0", "figure": "#008000", "ignore": "#777777"}
out, drafts = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
pages = {r["page"]: r for r in map(json.loads, (ROOT / "data/pages-v1/pages.jsonl").open(encoding="utf-8"))}
for name in sys.argv[3:]:
    page = pages[name]
    rows = parse(drafts / f"{name}.txt", page)
    numbers = [
        int(s.split()[0])
        for s in (drafts / f"{name}.txt").read_text("utf-8").splitlines()
        if s.split()[1] != "-"
    ]
    numbers.sort()
    image = Image.open(ROOT / f"data/pages-v1/images/{name}.jpg").convert("RGB")
    w, h = image.size
    plain = image.resize((2 * w, 2 * h), Image.Resampling.LANCZOS)
    boxed = plain.copy()
    d = ImageDraw.Draw(boxed)
    for n, (quad, kind, _) in zip(numbers, rows, strict=True):
        pts = [(2 * x, 2 * y) for x, y in quad]
        d.polygon(pts, outline=COLORS[kind], width=2)
        x, y = pts[0]
        d.rectangle((x, y - 2, x + 12 * len(str(n)) + 4, y + 18), fill="white")
        d.text((x + 2, y - 2), str(n), fill=COLORS[kind], font=FONT)
    for x in range(0, w, 50):
        for y0 in range(0, h, 200):
            d.text((2 * x, 2 * y0), f"{x}", fill="#ff00aa", font=FONT)
            d.line((2 * x, 2 * y0, 2 * x, 2 * y0 + 8), fill="#ff00aa", width=2)
    for y in range(0, h, 50):
        for x0 in (0, w - 25):
            d.text((2 * x0, 2 * y), f"{y}", fill="#ff00aa", font=FONT)
    step = h / 3
    for i in range(3):
        area = (0, int(2 * max(0, i * step - 25)), 2 * w, int(2 * min(h, (i + 1) * step + 25)))
        boxed.crop(area).save(out / f"{name}_{i + 1}.png")
        plain.crop(area).save(out / f"{name}_plain_{i + 1}.png")
    rgb = np.asarray(image)
    per = 14
    for s in range(0, len(rows), per):
        sheet = Image.new("RGB", (1300, per * 92), "white")
        d = ImageDraw.Draw(sheet)
        for i, (n, (quad, kind, text)) in enumerate(zip(numbers[s : s + per], rows[s : s + per], strict=True)):
            crop = crop_quad(rgb, np.array(quad))
            k = min(1230 / crop.width, 64 / crop.height)
            crop = crop.resize((max(1, int(crop.width * k)), max(1, int(crop.height * k))), Image.Resampling.LANCZOS)
            sheet.paste(crop, (60, i * 92))
            d.text((4, i * 92 + 20), str(n), fill="red", font=FONT)
            d.text((60, i * 92 + 66), f"[{kind}] {text}", fill=COLORS[kind], font=FONT)
        sheet.save(out / f"{name}_lines_{s // per + 1}.png")
