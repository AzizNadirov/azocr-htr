"""Draft transcriptions: one <page>.txt per page, lines of `<line number> <kind> <text>`.

Kinds: t text, T title, f formula (LaTeX), x ignore. A leading ?? marks an uncertain reading or a
box that needs fixing. The exporter refuses such lines until a person removes the mark.
"""

import re
from pathlib import Path

from azocr.metrics import is_cyrillic, normalize

KINDS = {"t": "text", "T": "title", "f": "formula", "x": "ignore"}
UNSURE = "??"


def parse(path: Path, n_lines: int) -> list[tuple[str, str]]:
    """(kind, text) per detected line. Fails unless every line has exactly one valid entry."""
    rows = {}
    for raw in path.read_text("utf-8").splitlines():
        m = re.fullmatch(r"(\d+) ([tTfx])(?: (.+))?", raw)
        if not m or int(m[1]) in rows:
            raise ValueError(f"{path.name}: bad or repeated entry: {raw!r}")
        text = normalize(m[3] or "")
        if (m[2] == "x") != (not text):
            raise ValueError(f"{path.name}: text and kind disagree: {raw!r}")
        if any(map(is_cyrillic, text)):
            raise ValueError(f"{path.name}: Cyrillic letter in {raw!r}")
        rows[int(m[1])] = (KINDS[m[2]], text)
    if sorted(rows) != list(range(n_lines)):
        raise ValueError(f"{path.name}: entries do not cover lines 0..{n_lines - 1}")
    return [rows[i] for i in range(n_lines)]
