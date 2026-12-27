import pytest

from azocr.drafts import parse
from azocr.labelstudio import prediction


def write(tmp_path, text):
    p = tmp_path / "photo_1.txt"
    p.write_text(text, encoding="utf-8")
    return p


def test_parse_and_convert(tmp_path):
    rows = parse(write(tmp_path, "0 T Çevrə\n1 x\n"), 2)
    assert rows == [("title", "Çevrə"), ("ignore", "")]
    quad = [[0, 0], [50, 0], [50, 10], [0, 10]]
    result = prediction({"page": "photo_1", "width": 100, "height": 100, "lines": [quad, quad]}, rows)
    assert [r["type"] for r in result] == ["rectangle", "labels", "textarea", "rectangle", "labels"]
    assert result[2]["value"]["text"] == ["Çevrə"]


@pytest.mark.parametrize("bad", ["0 t a\n", "0 t a\n0 t b\n", "0 t а\n1 x\n", "0 t\n1 x\n"])
def test_rejects_gaps_repeats_cyrillic_and_empty_text(tmp_path, bad):
    with pytest.raises(ValueError):
        parse(write(tmp_path, bad), 2)
