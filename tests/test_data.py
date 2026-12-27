import pytest
from PIL import Image

from azocr.data import load_folder


def test_load_folder(tmp_path):
    (tmp_path / "p1").mkdir()
    Image.new("L", (50, 20)).save(tmp_path / "p1" / "01.png")
    with pytest.raises(FileNotFoundError, match="no transcription"):
        load_folder(tmp_path)
    (tmp_path / "p1" / "01.txt").write_text("Şəki\n", encoding="utf-8")
    [line] = load_folder(tmp_path)
    assert (line.id, line.page, line.text.strip(), line.image.mode) == ("p1/01", "p1", "Şəki", "RGB")
