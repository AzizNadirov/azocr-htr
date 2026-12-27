"""Draft transcriptions: one <page>.txt per page, lines of `<box number> <kind> <text>`.

Kinds: t text, T title, f formula (LaTeX), g figure, x ignore, - delete the box. A leading ?? marks
an uncertain reading; the exporter refuses such lines until a person removes the mark.

An optional <page>.boxes moves or adds boxes: `<box number> x0 y0 x1 y1 x2 y2 x3 y3` in page pixels,
ordered TL, TR, BR, BL. New boxes take the numbers after the detected ones.
"""

import re
from pathlib import Path

from azocr.metrics import is_cyrillic, normalize

KINDS = {"t": "text", "T": "title", "f": "formula", "g": "figure", "x": "ignore", "-": None}
NO_TEXT = {"g", "x", "-"}
UNSURE = "??"
Quad = list[list[float]]


def parse(path: Path, page: dict) -> list[tuple[Quad, str, str]]:
    """(quad, kind, text) per kept box. Fails unless every box has exactly one valid entry."""
    quads: dict[int, Quad] = dict(enumerate(page["lines"]))
    boxes = path.with_suffix(".boxes")
    if boxes.exists():
        seen = set()
        for raw in boxes.read_text("utf-8").splitlines():
            n, *v = raw.split()
            if len(v) != 8 or int(n) in seen:
                raise ValueError(f"{boxes.name}: bad or repeated entry: {raw!r}")
            seen.add(int(n))
            q = [[float(v[i]), float(v[i + 1])] for i in range(0, 8, 2)]
            inside = all(-2 <= x <= page["width"] + 2 and -2 <= y <= page["height"] + 2 for x, y in q)
            if not inside or q[1][0] - q[0][0] < 5 or q[3][1] - q[0][1] < 5:
                raise ValueError(f"{boxes.name}: box off the page or not TL TR BR BL: {raw!r}")
            quads[int(n)] = q
    rows = {}
    for raw in path.read_text("utf-8").splitlines():
        m = re.fullmatch(r"(\d+) ([tTfgx-])(?: (.+))?", raw)
        if not m or int(m[1]) in rows:
            raise ValueError(f"{path.name}: bad or repeated entry: {raw!r}")
        text = normalize(m[3] or "")
        if (m[2] in NO_TEXT) != (not text):
            raise ValueError(f"{path.name}: text and kind disagree: {raw!r}")
        if any(map(is_cyrillic, text)):
            raise ValueError(f"{path.name}: Cyrillic letter in {raw!r}")
        rows[int(m[1])] = (KINDS[m[2]], text)
    if sorted(rows) != list(range(len(quads))) or sorted(quads) != sorted(rows):
        raise ValueError(f"{path.name}: entries must cover boxes 0..{len(quads) - 1}, once each")
    return [(quads[i], *rows[i]) for i in sorted(rows) if rows[i][0]]
