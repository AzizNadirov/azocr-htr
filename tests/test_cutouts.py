import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("torch")

from azocr.cutouts import Library, force_align, ink_of, render, writers_of


def peaks(ids, steps, classes=6):
    """Log probabilities that read `ids`, one letter every four steps."""
    p = np.full((steps, classes), 0.01)
    p[:, 0] = 0.9
    for k, i in enumerate(ids):
        p[2 + 4 * k] = 0.01
        p[2 + 4 * k, i] = 0.95
    return np.log(p)


def test_alignment_finds_each_letter_even_when_doubled():
    ids = [3, 3, 5]
    at, scores = force_align(peaks(ids, 14), ids)
    assert at == [2, 6, 10]
    assert scores.min() > np.log(0.9)
    assert force_align(peaks([3], 4)[:2], [3, 3]) is None


def line():
    """Three dark bars as the letters a, b, c on squared paper: 'ab c'."""
    im = Image.new("RGB", (384, 96), (225, 225, 220))
    d = ImageDraw.Draw(im)
    for x in range(0, 384, 40):
        d.line((x, 0, x, 96), fill=(190, 190, 200))
    for x, shade in ((60, 40), (140, 40), (300, 40)):
        d.rectangle((x, 30, x + 20, 70), fill=(shade, shade, 90))
    return im


def test_ink_leaves_out_the_squares():
    ink = ink_of(np.asarray(line()))
    assert ink[50, 70] > 0.8
    assert ink[50, 200] == ink[10, 120] == 0


def test_pieces_are_cut_and_put_together():
    library, ids = Library(), [1, 2, 5, 3]
    p = np.full((48, 6), 0.001)
    p[:, 0] = 0.99
    for at, i in ((8, 1), (18, 2), (28, 5), (38, 3)):
        p[at] = 0.001
        p[at, i] = 0.99
    library.add("w", line(), "ab c", np.log(p), ids)
    own = library.pieces["w"]
    assert set(own) == {"a", "b", "^ab$", "^c$"}
    assert [(q.start, q.stop) for q in own["^ab$"]] == [(60, 161)]
    rng = random.Random(0)
    assert library.split("w", "xa", rng) is None
    assert len(library.split("w", "ba", rng)) == 2
    image = render(library, [library.split("w", "ab", rng)], rng)
    assert image.width > 101 and np.asarray(image).min() < 130


def test_only_training_pages_have_a_writer(tmp_path):
    (tmp_path / "m.csv").write_text("page,group,split\np1,g,train\np2,g,val\np3,g,test\n")
    assert writers_of(tmp_path / "m.csv") == {"p1": "g"}
