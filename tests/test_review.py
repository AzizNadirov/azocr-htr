import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
from PIL import Image

from azocr.export import export_reviews
from azocr.review import Store, handler, reading_order

LINE = [[0, 0], [50, 0], [50, 10], [0, 10]]


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "pages/images").mkdir(parents=True)
    (tmp_path / "drafts").mkdir()
    rows = []
    for name in ("a", "b"):
        rows.append({"page": name, "width": 100, "height": 200, "lines": [LINE, LINE, LINE]})
        (tmp_path / f"drafts/{name}.txt").write_text("0 t ?? söz\n1 -\n2 g\n", "utf-8")
        (tmp_path / f"pages/images/{name}.jpg").write_bytes(b"jpg")
    (tmp_path / "pages/pages.jsonl").write_text("\n".join(map(json.dumps, rows)), "utf-8")
    (tmp_path / "m.csv").write_text("page,group,split\na,g,val\nb,g,test\n", "utf-8")
    return tmp_path


def store(f):
    return Store(f / "pages", f / "drafts", f / "m.csv", f / "reviews")


def test_reviews_survive_a_restart_and_the_last_one_counts(folder):
    s = store(folder)
    [page] = s.listing("val")
    [line] = page["lines"]
    assert (line["n"], line["text"], line["unsure"], line["review"]) == (0, "söz", True, None)
    s.save({"page": "a", "n": 0, "status": "skip", "text": "söz"})
    s.save({"page": "a", "n": 0, "status": "ok", "text": " üç  söz "})
    assert store(folder).listing("val")[0]["lines"][0]["review"] == {"status": "ok", "text": "üç söz"}


def test_a_review_is_dropped_when_its_box_moves(folder):
    store(folder).save({"page": "a", "n": 0, "status": "ok", "text": "söz"})
    (folder / "drafts/a.boxes").write_text("0 1 1 60 1 60 20 1 20\n")
    assert store(folder).listing("val")[0]["lines"][0]["review"] is None


@pytest.mark.parametrize("text", ["", "  ", "?? söz", "сöz"])
def test_bad_text_is_refused(folder, text):
    with pytest.raises(ValueError):
        store(folder).save({"page": "a", "n": 0, "status": "ok", "text": text})
    assert not (folder / "reviews").exists()


def test_test_pages_are_never_offered(folder):
    s = store(folder)
    assert list(s.pages) == ["a"]
    with pytest.raises(ValueError):
        s.save({"page": "b", "n": 0, "status": "ok", "text": "söz"})


def test_spreads_read_left_page_first():
    left, right = [[0, 90], [40, 90], [40, 99], [0, 99]], [[60, 0], [99, 0], [99, 9], [60, 9]]
    assert reading_order(left, 100, 99) < reading_order(right, 100, 99)
    assert reading_order(left, 100, 200) > reading_order(right, 100, 200)


def test_server_answers_only_local_names(folder):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(store(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        assert urllib.request.urlopen(f"{url}/image/a").read() == b"jpg"
        for path, headers, code in [("/image/a", {"Host": "evil.example"}, 403), ("/image/../m.csv", {}, 404)]:
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(urllib.request.Request(url + path, headers=headers))
            assert e.value.code == code
    finally:
        server.shutdown()
        server.server_close()


def test_export_takes_only_checked_lines(folder):
    Image.new("RGB", (100, 200)).save(folder / "pages/images/a.jpg")
    (folder / "drafts/a.txt").write_text("0 t bir\n1 t iki\n2 f x\n", "utf-8")
    split = {"a": "val", "b": "test"}

    def export(name):
        return export_reviews(folder / "reviews", folder / "drafts", folder / "pages", split, folder / name)

    s = store(folder)
    s.save({"page": "a", "n": 0, "status": "ok", "text": "biri"})
    s.save({"page": "a", "n": 1, "status": "skip", "text": "iki"})
    assert "val complete pages" not in export("one")
    lines = list((folder / "one").rglob("*.txt"))
    assert [p.read_text("utf-8") for p in lines] == ["biri\n"]
    s.save({"page": "a", "n": 2, "status": "ok", "text": "x"})
    assert export("two")["val complete pages"] == 1
    page = json.loads((folder / "two/val/pages.jsonl").read_text("utf-8"))
    assert sorted((r["kind"], r["text"]) for r in page["regions"]) == [("formula", "x"), ("ignore", ""), ("text", "biri")]


def test_unchecked_drafts_are_used_only_on_request(folder):
    (folder / "drafts/a.txt").write_text("0 t bir\n1 t ?? iki\n2 g\n", "utf-8")
    Image.new("RGB", (100, 200)).save(folder / "pages/images/a.jpg")
    paths = folder / "reviews", folder / "drafts", folder / "pages", {"a": "val", "b": "test"}
    assert not export_reviews(*paths, folder / "one")
    export_reviews(*paths, folder / "two", unchecked=True)
    assert [p.read_text("utf-8") for p in (folder / "two").rglob("*.txt")] == ["bir\n"]
