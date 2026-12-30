"""New handwritten lines assembled from pieces of real ones.

python -m azocr.cutouts --lines data/lines/train --model results/runs/<small run> --count 20000 --out data/cutouts-v1

Every line is aligned with its text by a trained recognizer and cut between letters. A new sentence uses
the pieces of one writer: whole words when that writer has them, otherwise the longest letter groups.
Output is Parquet with `image` and `text`, readable by `azocr.train --synthetic`.
"""

import argparse
import csv
import io
import itertools
import json
import multiprocessing
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from azocr.data import load_folder
from azocr.metrics import normalize

SIZE = 96  # height of a line while cutting
# nb7 holds two hands, judged by eye. Pages not named here belong to the notebook's main writer.
SECOND_HAND = {"nb7-lined-paper": {"photo_187", "photo_204"}}
LONGEST = 14  # letters in a group
BLOCK = 30  # columns that share a baseline


@dataclass
class Piece:
    line: int  # index in Library.inks
    start: int  # columns of that line
    stop: int
    color: tuple[float, float, float]
    baseline: float

    @property
    def width(self) -> int:
        return self.stop - self.start


def force_align(logp: np.ndarray, ids: list[int]) -> tuple[list[int], np.ndarray] | None:
    """Best CTC path through `ids`: the strongest step of each character, and its log probability there."""
    states = [0]
    for i in ids:
        states += [i, 0]
    steps, n = len(logp), len(states)
    cost, back = np.full(n, -np.inf), np.zeros((steps, n), np.int8)
    cost[:2] = logp[0, states[:2]]
    may_skip = np.array([s >= 2 and states[s] != 0 and states[s] != states[s - 2] for s in range(n)])
    for t in range(1, steps):
        one = np.concatenate([[-np.inf], cost[:-1]])
        two = np.where(may_skip, np.concatenate([[-np.inf, -np.inf], cost[:-2]]), -np.inf)
        options = np.stack([cost, one, two])
        back[t] = options.argmax(0)
        cost = options.max(0) + logp[t, states]
    s = n - 1 if cost[-1] >= cost[-2] else n - 2
    if not np.isfinite(cost[s]):
        return None
    path = [s]
    for t in range(steps - 1, 0, -1):
        s -= int(back[t, s])
        path.append(s)
    path = np.array(path[::-1])
    peaks, scores = [], []
    for k, i in enumerate(ids):
        at = np.flatnonzero(path == 2 * k + 1)
        best = at[logp[at, i].argmax()]
        peaks.append(int(best))
        scores.append(logp[best, i])
    return peaks, np.array(scores)


def ink_of(rgb: np.ndarray) -> np.ndarray:
    """Ink strength per pixel with paper, shadows and printed squares removed."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    paper = cv2.GaussianBlur(cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8)), (0, 0), 12)
    dark = np.clip(1 - grey / np.maximum(paper, 1), 0, 1)
    full = max(np.percentile(dark, 98), 0.15)  # typical pen stroke
    ink = np.clip((dark / full - 0.42) / 0.4, 0, 1)  # squares are fainter than the pen
    for kernel in ((1, 50), (72, 1)):  # what is left of them: strokes too long and straight for a letter
        ink = ink - cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
    return ink


def drop_neighbours(ink: np.ndarray) -> np.ndarray:
    """Remove strokes of the lines above and below: parts that touch the edge and stay near it."""
    _, label, stats, _ = cv2.connectedComponentsWithStats((ink > 0.3).astype(np.uint8), connectivity=8)
    h, out = ink.shape[0], ink.copy()
    for k in range(1, len(stats)):
        _, y, _, height, area = stats[k]
        at_top, at_bottom = y <= 1 and y + height < 0.3 * h, y + height >= h - 1 and y > 0.78 * h
        if at_top or at_bottom or area < 6:
            out[label == k] = 0
    return out


def baseline_of(ink: np.ndarray) -> float:
    """Row under the small letters: the lowest row that still has half of the densest row's ink."""
    rows = np.convolve(ink.sum(1), np.ones(5) / 5, "same")
    return float(np.flatnonzero(rows >= 0.5 * rows.max())[-1]) if rows.max() > 0 else 0.7 * len(ink)


class Library:
    """Pieces by writer and text."""

    def __init__(self) -> None:
        self.pieces: dict[str, dict[str, list[Piece]]] = {}
        self.inks: list[np.ndarray] = []  # one per line, 0 paper .. 255 ink
        self.count: Counter[str] = Counter()

    def ink(self, p: Piece) -> np.ndarray:
        return self.inks[p.line][:, p.start : p.stop].astype(np.float32) / 255

    def add(self, writer: str, image: Image.Image, text: str, logp: np.ndarray, ids: list[int]) -> None:
        aligned = force_align(logp, ids)
        if aligned is None or len(ids) != len(text):
            self.count["lines not aligned"] += 1
            return
        peaks, scores = aligned
        width = max(1, round(image.width * SIZE / image.height))
        rgb = np.asarray(image.convert("RGB").resize((width, SIZE), Image.Resampling.BICUBIC))
        ink = drop_neighbours(ink_of(rgb))
        x = (np.array(peaks) + 0.5) * width / len(logp)
        columns = np.convolve(ink.sum(0), np.ones(3) / 3, "same")
        cuts = [0]
        for a, b in itertools.pairwise(x):  # the emptiest column between two letters
            lo, hi = int(a + 0.25 * (b - a)), int(a + 0.9 * (b - a)) + 1
            lo, hi = min(lo, width - 1), min(max(hi, lo + 1), width)
            cuts.append(lo + int(columns[lo:hi].argmin()))
        cuts.append(width)
        self.count["lines"] += 1
        self.inks.append((ink * 255).astype(np.uint8))
        strong = rgb[ink > 0.8]
        color = tuple(map(float, np.median(strong, axis=0))) if len(strong) else (50.0, 50.0, 90.0)
        has_ink = ink.sum(0) > 0.5
        bases = [baseline_of(ink[:, max(0, m - 150) : m + 150]) for m in range(BLOCK // 2, width + BLOCK, BLOCK)]
        start = 0
        for word in text.split(" "):
            for i in range(start, start + len(word)):
                for j in range(i + 1, min(start + len(word), i + LONGEST) + 1):
                    whole = i == start and j == start + len(word)
                    # Letter groups must be read with confidence, or the cut may hold another letter.
                    if scores[i:j].min() > (np.log(0.2) if whole else np.log(0.5)):
                        self._cut(writer, text[i:j], has_ink, bases, color, cuts[i], cuts[j], whole, j - i)
            start += len(word) + 1

    def _cut(self, writer, text, has_ink, bases, color, a, b, whole, chars) -> None:
        used = np.flatnonzero(has_ink[a:b])
        if len(used) < 3:
            return
        a, b = int(a + used[0]), int(a + used[-1] + 1)
        piece = Piece(len(self.inks) - 1, a, b, color, bases[(a + b) // 2 // BLOCK])
        self.pieces.setdefault(writer, {}).setdefault("^" + text + "$" if whole else text, []).append(piece)
        self.count["words" if whole else "letter groups"] += 1

    def drop_odd_sizes(self) -> None:
        """A piece far narrower or wider than this writer's letters usually holds the wrong ink."""
        for own in self.pieces.values():
            pitch = np.median(
                [p.width / len(t[1:-1]) for t, ps in own.items() if t[0] == "^" and len(t) > 5 for p in ps]
            )
            for text in list(own):
                chars = len(text.strip("^$")) or 1
                low, high = (0.55, 1.7) if chars > 2 else (0.15, 2.2)
                keep = [p for p in own[text] if low * pitch <= p.width / chars <= high * pitch]
                self.count["pieces of odd size"] += len(own[text]) - len(keep)
                if keep:
                    own[text] = keep
                else:
                    del own[text]

    def split(self, writer: str, word: str, rng: random.Random) -> list[Piece] | None:
        """Pieces that spell `word`, or None if this writer lacks a letter."""
        own = self.pieces[writer]
        if (whole := own.get("^" + word + "$")) and rng.random() < 0.8:
            return [rng.choice(whole)]
        out, i = [], 0
        while i < len(word):
            sizes = [n for n in range(min(LONGEST, len(word) - i), 0, -1) if word[i : i + n] in own]
            if not sizes:
                return None
            n = sizes[0] if rng.random() < 0.75 else rng.choice(sizes)
            out.append(rng.choice(own[word[i : i + n]]))
            i += n
        return out


def render(library: Library, words: list[list[Piece]], rng: random.Random) -> Image.Image:
    """Put pieces on one baseline over fresh paper."""
    height, base = 150, 95
    space, slope = rng.uniform(16, 34), rng.uniform(-0.012, 0.012)
    placed, x = [], rng.uniform(4, 20)
    for pieces in words:
        for k, p in enumerate(pieces):
            if k:
                x -= rng.uniform(0, 3)  # letters of a word touch
            y = base - p.baseline + slope * x + rng.uniform(-1.5, 1.5)
            placed.append((round(x), round(y), p))
            x += p.width
        x += space
    width = int(x - space + rng.uniform(4, 20))
    ink = np.zeros((height, width), np.float32)
    for x0, y0, p in placed:
        part = library.ink(p)
        top, left = max(0, y0), max(0, x0)
        bottom, right = min(height, y0 + part.shape[0]), min(width, x0 + part.shape[1])
        area = ink[top:bottom, left:right]
        np.maximum(area, part[top - y0 : bottom - y0, left - x0 : right - x0], out=area)
    paper = np.empty((height, width, 3), np.float32)
    shade = rng.uniform(165, 240)
    paper[:] = [shade + rng.uniform(-6, 8), shade, shade + rng.uniform(-22, 12)]
    light = np.linspace(rng.uniform(0.82, 1.05), rng.uniform(0.82, 1.05), width, dtype=np.float32)
    paper *= light[None, :, None]
    if rng.random() < 0.85:  # squared or lined paper
        cell, shade = rng.uniform(32, 75), rng.uniform(0.68, 0.93)
        directions = [(0, height)] + ([(1, width)] if rng.random() < 0.8 else [])
        for axis, size in directions:
            for at in np.arange(rng.uniform(0, cell), size, cell).astype(int):
                paper[(slice(at, at + 2), slice(None)) if axis == 0 else (slice(None), slice(at, at + 2))] *= shade
    color = np.array(rng.choice(placed)[2].color, np.float32).clip(15, 120) * rng.uniform(0.6, 1)
    alpha = (ink * rng.uniform(0.85, 1.0))[..., None]
    out = paper * (1 - alpha) + color * alpha
    out += np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(1, 5), out.shape)
    rows = np.flatnonzero(ink.sum(1) > 0.5)
    pad = rng.randint(2, 10)
    out = out[max(0, rows[0] - pad) : rows[-1] + pad + 1]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def build(folder: Path, run: Path, writers: dict[str, str]) -> Library:
    import torch

    from azocr.train import Recognizer, to_array

    torch.set_num_threads(4)
    model, library = Recognizer("small", run).eval(), Library()
    for line in load_folder(folder):
        text = normalize(line.text)
        ids = model.encode(text)
        if ids is None:
            library.count["lines with unknown characters"] += 1
            continue
        with torch.no_grad():
            logp = model(torch.from_numpy(to_array(line.image, 3200))[None])[0].log_softmax(-1).numpy()
        library.add(writers[Path(line.page).name], line.image, text, logp, ids)
    library.drop_odd_sizes()
    return library


def writers_of(manifest: Path) -> dict[str, str]:
    """Writer per training page. Validation and test pages are absent, so using one fails."""
    with open(manifest, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    return {r["page"]: r["group"] + ("/b" if r["page"] in SECOND_HAND.get(r["group"], ()) else "") for r in rows}


def generate(job: tuple[Library, list[str], Path, int, int]) -> tuple[list[bytes], list[str], Counter]:
    """`count` lines the recognizer can read back. The others usually hold a wrong or damaged piece."""
    import torch
    from rapidfuzz.distance import Levenshtein

    from azocr.train import Recognizer

    library, texts, run, count, seed = job
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, rng = Recognizer("small", run), random.Random(seed)
    writers = sorted(library.pieces)
    own_words = {w: [t[1:-1] for t in library.pieces[w] if t[0] == "^" and len(t) > 2] for w in writers}
    images, labels, done = [], [], Counter()
    while len(images) < count:
        writer = rng.choice(writers)
        words = normalize(rng.choice(texts)).split(" ")
        first = rng.randrange(len(words))
        words = words[first : first + rng.randint(2, 7)]
        if rng.random() < 0.3:  # real words of this writer, with their digits, formulas and rare signs
            words = rng.choices(own_words[writer], k=rng.randint(2, 7))
        parts = [(w, pieces) for w in words if (pieces := library.split(writer, w, rng))]
        if not parts:
            continue
        text, image = " ".join(w for w, _ in parts), render(library, [pieces for _, pieces in parts], rng)
        [read] = model.read([image])
        if Levenshtein.distance(text, read) > 0.3 * len(text):
            done["dropped: " + writer] += 1
            continue
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=rng.randint(60, 92))
        images.append(buffer.getvalue())
        labels.append(text)
        done[writer] += 1
    return images, labels, done


def main() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lines", type=Path, required=True, help="line crops of training pages")
    p.add_argument("--model", type=Path, required=True, help="run folder of a trained small model")
    p.add_argument(
        "--texts", type=Path, default=Path("data/htr-synthetic"), help="Parquet files to take sentences from"
    )
    p.add_argument("--manifest", type=Path, default=Path("labeling/pages-v1.csv"))
    p.add_argument("--count", type=int, default=20000)
    p.add_argument("--workers", type=int, default=4, help="each needs about 1 GB of memory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="new folder")
    args = p.parse_args()
    args.out.mkdir(parents=True)

    library = build(args.lines, args.model, writers_of(args.manifest))
    print(dict(library.count))
    for w, own in sorted(library.pieces.items()):
        print(
            w,
            len(own),
            "different pieces, missing",
            "".join(c for c in "abcçdeəfgğhxıijkqlmnoöprsştuüvyz" if c not in own),
        )
    texts = pq.read_table(min(args.texts.rglob("train-*.parquet")), columns=["text"])["text"].to_pylist()
    share = -(-args.count // args.workers)
    jobs = [(library, texts, args.model, share, args.seed * 1000 + k) for k in range(args.workers)]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(generate, jobs)
    images = [{"bytes": b} for r in results for b in r[0]]
    labels = [t for r in results for t in r[1]]
    done = sum((r[2] for r in results), Counter())
    pq.write_table(pa.table({"image": images, "text": labels}), args.out / "train-cutouts.parquet")
    info = {"args": vars(args), "library": library.count, "lines": done}
    (args.out / "info.json").write_text(json.dumps(info, default=str, indent=1, ensure_ascii=False), "utf-8")
    print(dict(sorted(done.items())))


if __name__ == "__main__":
    main()
