import pytest

from azocr.drafts import parse
from azocr.labelstudio import prediction

QUAD = [[0, 0], [50, 0], [50, 10], [0, 10]]
PAGE = {"page": "photo_1", "width": 100, "height": 100, "lines": [QUAD, QUAD]}


def write(tmp_path, text, boxes=None):
    p = tmp_path / "photo_1.txt"
    p.write_text(text, encoding="utf-8")
    if boxes:
        p.with_suffix(".boxes").write_text(boxes)
    return p


def test_parse_move_add_delete_and_convert(tmp_path):
    rows = parse(
        write(tmp_path, "0 T Çevrə\n1 -\n2 x\n", "0 5 5 60 5 60 20 5 20\n2 1 50 90 50 90 70 1 70\n"), PAGE
    )
    assert [(k, t) for _, k, t in rows] == [("title", "Çevrə"), ("ignore", "")]
    assert rows[0][0][0] == [5, 5]
    result = prediction(PAGE, rows)
    assert [r["type"] for r in result] == ["rectangle", "labels", "textarea", "rectangle", "labels"]
    assert result[2]["value"]["text"] == ["Çevrə"] and result[0]["value"]["x"] == 5


def test_detected_boxes_without_drafts():
    assert len(prediction(PAGE)) == 4


@pytest.mark.parametrize("bad", ["0 t a\n", "0 t a\n0 t b\n", "0 t а\n1 x\n", "0 t\n1 x\n"])
def test_rejects_gaps_repeats_cyrillic_and_empty_text(tmp_path, bad):
    with pytest.raises(ValueError):
        parse(write(tmp_path, bad), PAGE)


@pytest.mark.parametrize("bad", ["0 5 5 60 5\n", "0 60 5 5 5 5 20 60 20\n", "0 5 5 600 5 600 20 5 20\n"])
def test_rejects_bad_boxes(tmp_path, bad):
    with pytest.raises(ValueError):
        parse(write(tmp_path, "0 t a\n1 x\n", bad), PAGE)
