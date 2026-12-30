"""Checked labels -> training data. Reads the review page's answers, or Label Studio JSON exports.

<out>/<split>/lines/<page>/<nnn>.png + .txt   line crops, readable by `azocr <model> --data`
<out>/<split>/pages.jsonl                     typed regions per page, top to bottom, for PaddleOCR-VL
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from azocr.detect import crop_quad
from azocr.drafts import UNSURE
from azocr.labelstudio import to_quad
from azocr.metrics import is_cyrillic, normalize
from azocr.review import TO_REVIEW, load_reviews, numbered, reading_order, valid

NO_TEXT = {"figure", "ignore"}


def regions(annotation: dict) -> list[dict]:
    """Merge the box, type and text results that share a region id."""
    merged: dict[str, dict] = {}
    for r in annotation["result"]:
        if r["type"] not in {"rectangle", "labels", "rectanglelabels", "textarea"}:
            continue
        value = r["value"]
        region = merged.setdefault(r["id"], {"kind": None, "text": ""})
        if "x" in value:
            region["quad"] = to_quad(value, r["original_width"], r["original_height"])
        if labels := value.get("labels"):
            region["kind"] = labels[0]
        if "text" in value:
            text = value["text"]
            region["text"] = "\n".join(text) if isinstance(text, list) else text
    found = [r for r in merged.values() if "quad" in r]
    return sorted(found, key=lambda r: (np.mean(r["quad"], axis=0)[1], r["quad"][0][0]))


def export_reviews(
    reviews: Path, drafts: Path, pages: Path, split: dict[str, str], out: Path, unchecked: bool = False
) -> Counter[str]:
    """Checked lines become crops. A page also becomes a page record once all its lines are settled."""
    answers = load_reviews(reviews)
    count: Counter[str] = Counter()
    for page in map(json.loads, (pages / "pages.jsonl").read_text("utf-8").splitlines()):
        name, path = page["page"], drafts / f"{page['page']}.txt"
        if split[name] == "test" or not path.exists() or not (unchecked or any(p == name for p, _ in answers)):
            continue
        rows = sorted(numbered(path, page), key=lambda r: reading_order(r[1], page["width"], page["height"]))
        root = out / split[name]
        rgb = np.asarray(Image.open(pages / "images" / f"{name}.jpg").convert("RGB"))
        kept, complete = [], True
        for n, quad, kind, draft in rows:
            text = ""
            if kind in TO_REVIEW:
                answer = valid(answers.get((name, n)), quad)
                status = answer["status"] if answer else "not checked"
                if unchecked and not answer and not draft.startswith(UNSURE):
                    answer, status = {"text": draft}, "draft used"
                count[f"{split[name]} {kind}: {status}"] += 1
                if status == "skip":
                    kind = "ignore"
                elif status not in {"ok", "draft used"}:
                    complete = False
                    continue
                else:
                    text = answer["text"]
            kept.append({"kind": kind, "quad": quad, "text": text})
            if kind in {"text", "title"}:
                folder = root / "lines" / name
                folder.mkdir(parents=True, exist_ok=True)
                crop_quad(rgb, np.array(quad)).save(folder / f"{n:03d}.png")
                (folder / f"{n:03d}.txt").write_text(text + "\n", "utf-8")
        if complete:
            root.mkdir(parents=True, exist_ok=True)
            with open(root / "pages.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"page": name, "regions": kept}, ensure_ascii=False) + "\n")
            count[f"{split[name]} complete pages"] += 1
    return count


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path, nargs="*", help="JSON files exported from Label Studio")
    p.add_argument("--reviews", type=Path, help="folder with the review page's answers, such as data/reviews-v1")
    p.add_argument("--unchecked", action="store_true", help="with --reviews: use drafts nobody has checked. Never for final results")
    p.add_argument("--drafts", type=Path, default=Path("data/drafts-v2"))
    p.add_argument("--pages", type=Path, default=Path("data/pages-v1"))
    p.add_argument("--manifest", type=Path, default=Path("labeling/pages-v1.csv"))
    p.add_argument("--out", type=Path, required=True, help="new folder")
    args = p.parse_args()
    if bool(args.export) == bool(args.reviews):
        p.error("give either Label Studio exports or --reviews")
    if args.out.exists():
        p.error(f"{args.out} already exists, choose a new version name")

    with open(args.manifest, encoding="utf-8", newline="") as f:
        split = {r["page"]: r["split"] for r in csv.DictReader(f)}
    count: Counter[str] = Counter()
    if args.reviews:
        count = export_reviews(args.reviews, args.drafts, args.pages, split, args.out, args.unchecked)
    for t in (t for path in args.export for t in json.loads(path.read_text("utf-8"))):
        page = t["data"]["page"]
        done = [a for a in t["annotations"] if not a.get("was_cancelled")]
        if not done:
            count["pages not labeled"] += 1
            continue
        latest = max(done, key=lambda a: a["updated_at"])
        status = [r["value"]["choices"][0] for r in latest["result"] if r["type"] == "choices"]
        if status == ["reject page"]:
            count["pages rejected"] += 1
            continue
        if split[page] == "test":
            raise SystemExit(f"{page} is a held-out test page and must not be exported")
        root = args.out / split[page]
        folder = root / "lines" / page
        folder.mkdir(parents=True)
        rgb = np.asarray(Image.open(args.pages / "images" / f"{page}.jpg").convert("RGB"))
        kept = []
        for i, r in enumerate(regions(latest)):
            text = normalize(r["text"]) if r["kind"] != "table" else r["text"].strip()
            if r["kind"] is None or (not text and r["kind"] not in NO_TEXT):
                count["regions skipped, no type or text"] += 1
                continue
            if text.startswith(UNSURE):
                count["regions skipped, still marked ??"] += 1
                continue
            if any(map(is_cyrillic, text)):
                print(f"warning: Cyrillic letters in {page}: {text}")
            quad = [[round(v, 1) for v in pt] for pt in r["quad"]]
            kept.append({"kind": r["kind"], "quad": quad, "text": "" if r["kind"] in NO_TEXT else text})
            if r["kind"] in {"text", "title"}:
                crop_quad(rgb, np.array(r["quad"])).save(folder / f"{i:03d}.png")
                (folder / f"{i:03d}.txt").write_text(text + "\n", "utf-8")
                count[f"{split[page]} lines"] += 1
        with open(root / "pages.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"page": page, "regions": kept}, ensure_ascii=False) + "\n")
        count[f"{split[page]} pages"] += 1
    for k, n in sorted(count.items()):
        print(f"{k}: {n}")


if __name__ == "__main__":
    main()
