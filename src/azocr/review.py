"""Review page: check draft transcriptions one line at a time. python -m azocr.review -> http://127.0.0.1:8090

Every decision is appended to <reviews>/reviews.jsonl; the last one for a line counts. Standard library only.
"""

import argparse
import csv
import json
import os
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from azocr.drafts import UNSURE, parse
from azocr.metrics import is_cyrillic, normalize

STATUSES = {"ok", "skip", "bad_box"}
TO_REVIEW = {"text", "title", "formula"}


def numbered(path: Path, page: dict) -> list[tuple[int, list, str, str]]:
    """(box number, quad, kind, text) per kept box of a draft."""
    entries = [s.split(" ", 2) for s in path.read_text("utf-8").splitlines()]
    kept = sorted(int(e[0]) for e in entries if e[1] != "-")
    return [(n, *row) for n, row in zip(kept, parse(path, page), strict=True)]


def reading_order(quad: list, width: float, height: float) -> tuple[bool, float]:
    """Top to bottom; on a two-page spread the left page comes first."""
    x, y = (sum(p[i] for p in quad) / 4 for i in (0, 1))
    return (width > height and x > width / 2, y)


def load_reviews(folder: Path) -> dict[tuple[str, int], dict]:
    path = folder / "reviews.jsonl"
    if not path.exists():
        return {}
    records = map(json.loads, path.read_text("utf-8").splitlines())
    return {(r["page"], r["n"]): r for r in records}


def valid(review: dict | None, quad: list) -> dict | None:
    """A review counts only while the box it was made for is unchanged."""
    return review if review and review["quad"] == quad else None


class Store:
    def __init__(self, pages: Path, drafts: Path, manifest: Path, reviews: Path):
        self.images, self.folder = pages / "images", reviews
        self.lock = threading.Lock()
        self.reviews = load_reviews(reviews)
        with open(manifest, encoding="utf-8", newline="") as f:
            split = {r["page"]: r["split"] for r in csv.DictReader(f)}
        self.pages: dict[str, dict] = {}
        for page in map(json.loads, (pages / "pages.jsonl").read_text("utf-8").splitlines()):
            name, path = page["page"], drafts / f"{page['page']}.txt"
            if not path.exists() or split[name] == "test":
                continue
            w, h = page["width"], page["height"]
            lines = [
                {"n": n, "quad": q, "kind": k, "text": t.removeprefix(UNSURE).strip(), "unsure": t.startswith(UNSURE)}
                for n, q, k, t in numbered(path, page)
                if k in TO_REVIEW
            ]
            lines.sort(key=lambda r: reading_order(r["quad"], w, h))
            self.pages[name] = {"page": name, "split": split[name], "width": w, "height": h, "lines": lines}

    def listing(self, split: str) -> list[dict]:
        out = []
        for p in self.pages.values():
            if p["split"] == split:
                lines = []
                for line in p["lines"]:
                    r = valid(self.reviews.get((p["page"], line["n"])), line["quad"])
                    lines.append(line | {"review": r and {"status": r["status"], "text": r["text"]}})
                out.append(p | {"lines": lines})
        return out

    def save(self, body: dict) -> dict:
        page = self.pages.get(body.get("page"))
        line = next((x for x in page["lines"] if x["n"] == body.get("n")), None) if page else None
        status, text = body.get("status"), body.get("text")
        if line is None or status not in STATUSES or not isinstance(text, str):
            raise ValueError("Unknown line or answer")
        text = normalize(text)
        if status == "ok" and not text:
            raise ValueError("The text is empty. Type it, or press Can't read.")
        if status == "ok" and text.startswith(UNSURE):
            raise ValueError("Remove the ?? at the start.")
        if status == "ok" and (bad := sorted(set(filter(is_cyrillic, text)))):
            raise ValueError(f"Cyrillic letters: {' '.join(bad)}. Type the Latin ones.")
        record = {"page": page["page"], "n": line["n"], "status": status, "text": text, "kind": line["kind"]}
        record |= {"quad": line["quad"], "draft": line["text"], "time": datetime.now(UTC).isoformat(timespec="seconds")}
        with self.lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            with open(self.folder / "reviews.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.reviews[page["page"], line["n"]] = record
        return {"status": status, "text": text}


def handler(store: Store) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes, kind: str, cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def json(self, code: int, value) -> None:
            self.reply(code, json.dumps(value, ensure_ascii=False).encode(), "application/json")

        def local(self) -> bool:
            """Refuse other host names, so that no website can reach the photos through the browser."""
            if self.headers.get("Host", "").rsplit(":", 1)[0] in {"127.0.0.1", "localhost"}:
                return True
            self.json(403, {"error": "Open this page as http://127.0.0.1"})
            return False

        def do_GET(self) -> None:
            if not self.local():
                return
            url = urlsplit(self.path)
            name = url.path.removeprefix("/image/")
            if url.path == "/":
                html = Path(__file__).with_name("review.html").read_bytes()
                self.reply(200, html, "text/html; charset=utf-8")
            elif url.path == "/api/lines":
                self.json(200, store.listing(parse_qs(url.query).get("split", ["val"])[0]))
            elif name in store.pages:
                self.reply(200, (store.images / f"{name}.jpg").read_bytes(), "image/jpeg", "max-age=3600")
            else:
                self.json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if not self.local():
                return
            size = int(self.headers.get("Content-Length") or 0)
            if self.path != "/api/review" or self.headers.get_content_type() != "application/json" or size > 100_000:
                self.json(400, {"error": "Bad request"})
                return
            try:
                self.json(200, store.save(json.loads(self.rfile.read(size))))
            except (ValueError, AttributeError) as e:
                self.json(400, {"error": str(e)})
            except OSError as e:
                self.json(500, {"error": f"Not saved: {e}"})

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages", type=Path, default=Path("data/pages-v1"))
    p.add_argument("--drafts", type=Path, default=Path("data/drafts-v2"))
    p.add_argument("--manifest", type=Path, default=Path("labeling/pages-v1.csv"))
    p.add_argument("--reviews", type=Path, default=Path("data/reviews-v1"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090)
    args = p.parse_args()
    store = Store(args.pages, args.drafts, args.manifest, args.reviews)
    print(f"{len(store.pages)} pages, http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), handler(store)).serve_forever()


if __name__ == "__main__":
    main()
