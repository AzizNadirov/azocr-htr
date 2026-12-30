import random

import pytest
from PIL import Image

pytest.importorskip("torch")

from azocr.train import augment, fits, like_notebooks, to_array, usable


def test_output_characters():
    assert all(map(usable, ["", " ", *"əƏğıİöüşç7₂²√απ→“°"]))
    assert not any(map(usable, "жЖ中あ한"))


def test_ctc_needs_an_extra_step_between_equal_letters():
    assert fits([1, 2, 3], 24)
    assert not fits([1, 1, 2], 24)


@pytest.mark.parametrize("rng", [None, random.Random(0)])
def test_narrow_synthetic_lines_become_wide_enough(rng):
    line = Image.new("RGB", (400, 70), "white")
    line.paste("black", (20, 25, 380, 45))
    assert fits([1, 2] * 35, to_array(like_notebooks(line, 70, rng)).shape[-1])


def test_augment_keeps_the_line():
    line = Image.new("RGB", (1000, 60), "white")
    line.paste("black", (0, 25, 1000, 35))
    for seed in range(20):
        a = to_array(augment(line, random.Random(seed)))
        assert a[..., :40].min() < -0.2 and a[..., -40:].min() < -0.2
