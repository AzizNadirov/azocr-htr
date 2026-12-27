"""Write Label Studio import tasks with the detected lines as pre-annotations."""

import argparse
import csv
import json
import math
from pathlib import Path


def to_rect(quad: list[list[float]], width: int, height: int) -> dict:
    """Quad (TL, TR, BR, BL) -> Label Studio rectangle, in percent, rotated about its TL."""
    (x0, y0), (x1, y1), _, (x3, y3) = quad
    return {
        "x": 100 * x0 / width,
        "y": 100 * y0 / height,
        "width": 100 * math.hypot(x1 - x0, y1 - y0) / width,
        "height": 100 * math.hypot(x3 - x0, y3 - y0) / height,
        "rotation": math.degrees(math.atan2(y1 - y0, x1 - x0)) % 360,
    }


def to_quad(value: dict, width: int, height: int) -> list[list[float]]:
    """Inverse of to_rect."""
    x, y = value["x"] * width / 100, value["y"] * height / 100
    w, h = value["width"] * width / 100, value["height"] * height / 100
    a = math.radians(value.get("rotation", 0))
    ux, uy, vx, vy = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
    return [
        [x, y],
        [x + w * ux, y + w * uy],
        [x + w * ux + h * vx, y + w * uy + h * vy],
        [x + h * vx, y + h * vy],
    ]


def prediction(page: dict, drafts: list[tuple[str, str]] | None = None) -> list[dict]:
    """Label Studio results for the detected lines, with draft kinds and texts if given."""
    drafts = drafts or [("text", "")] * len(page["lines"])
    size = {"original_width": page["width"], "original_height": page["height"]}
    result = []
    for i, (quad, (kind, text)) in enumerate(zip(page["lines"], drafts, strict=True)):
        rect = to_rect(quad, page["width"], page["height"])
        common = {"id": f"line{i:03d}", "to_name": "image", "image_rotation": 0} | size
        result.append(common | {"from_name": "bbox", "type": "rectangle", "value": rect})
        result.append(
            common
            | {"from_name": "kind", "type": "labels", "value": rect | {"labels": [kind]}}
        )
        if text:
            result.append(
                common
                | {"from_name": "transcription", "type": "textarea", "value": rect | {"text": [text]}}
            )
    return result


def task(page: dict, url_prefix: str) -> dict:
    return {
        "data": {"image": f"{url_prefix}{page['page']}.jpg", "page": page["page"]},
        "predictions": [{"model_version": "ppocrv6-medium-det", "result": prediction(page)}],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pages", type=Path, help="folder made by azocr.prepare, inside data/")
    p.add_argument("manifest", type=Path, help="CSV with columns page,group,split")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    args = p.parse_args()

    with open(args.manifest, encoding="utf-8", newline="") as f:
        split = {r["page"]: r["split"] for r in csv.DictReader(f)}
    images = (args.pages / "images").resolve().relative_to(args.data_root.resolve())
    prefix = f"/data/local-files/?d={images}/"
    pages = [json.loads(s) for s in (args.pages / "pages.jsonl").read_text("utf-8").splitlines()]
    for name in ("train", "val"):
        tasks = [task(x, prefix) for x in pages if split[x["page"]] == name]
        out = args.pages / f"labelstudio-{name}.json"
        out.write_text(json.dumps(tasks), "utf-8")
        print(f"{out}: {len(tasks)} pages, {sum(len(t['predictions'][0]['result']) // 2 for t in tasks)} lines")


if __name__ == "__main__":
    main()
