"""Turn a Telegram photo export into upright pages with detected text lines.

raw/photo_12@....jpg  ->  <out>/images/photo_12.jpg  +  <out>/pages.jsonl
Raw files are never modified. Finished pages are skipped, so a run can be resumed.
"""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

_models = None


def raw_photos(raw: Path) -> dict[str, Path]:
    found = {}
    for p in raw.glob("*.jpg"):
        m = re.match(r"(photo_\d+)@", p.name)
        if m and "_thumb" not in p.stem:
            if m[1] in found:
                raise ValueError(f"duplicate id {m[1]}: {found[m[1]].name}, {p.name}")
            found[m[1]] = p
    return dict(sorted(found.items(), key=lambda kv: int(kv[0].split("_")[1])))


def _init(threads: int) -> None:
    global _models
    from azocr.detect import LineDetector
    from azocr.recognizers import PPOCR

    rec = PPOCR("PaddlePaddle/PP-OCRv6_small_rec_onnx", threads=threads)
    _models = LineDetector(threads=threads), rec


def _prepare(job: tuple[str, Path, Path, int | None]) -> dict:
    from azocr.detect import orientation

    page, src, out, turn = job
    detector, recognizer = _models
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(src)).convert("RGB"))
    margin = None
    if turn is None:
        turn, margin = orientation(rgb, detector, recognizer)
    rgb = np.rot90(rgb, turn // 90).copy()
    lines = detector.lines(rgb)
    Image.fromarray(rgb).save(out / "images" / f"{page}.jpg", quality=95)
    record = {
        "page": page,
        "source": src.name,
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "turn_ccw": turn,
        "turn_margin": None if margin is None else round(margin, 3),
        "lines": [np.round(q, 1).tolist() for q in lines],
    }
    (out / "pages" / f"{page}.json").write_text(json.dumps(record), "utf-8")
    return record


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--exclude", nargs="*", default=[], help="page ids to leave out")
    p.add_argument("--turn", nargs="*", default=[], metavar="PAGE=DEG", help="fix orientation")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()

    turns = {k: int(v) for k, v in (t.split("=") for t in args.turn)}
    photos = {k: v for k, v in raw_photos(args.raw).items() if k not in args.exclude}
    if unknown := turns.keys() - photos.keys():
        p.error(f"unknown pages: {sorted(unknown)}")
    for d in ("images", "pages"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    jobs = [
        (k, v, args.out, turns.get(k))
        for k, v in photos.items()
        if k in turns or not (args.out / "pages" / f"{k}.json").exists()
    ]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(8,)) as pool:
        for i, r in enumerate(pool.map(_prepare, jobs), 1):
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", r["page"], flush=True)
    records = [json.loads((args.out / "pages" / f"{k}.json").read_text("utf-8")) for k in photos]
    with open(args.out / "pages.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    print(f"{len(records)} pages, {sum(len(r['lines']) for r in records)} lines -> {args.out}")


if __name__ == "__main__":
    main()
