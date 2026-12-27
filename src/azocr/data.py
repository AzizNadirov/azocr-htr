import io
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image


@dataclass
class Line:
    id: str
    page: str
    image: Image.Image
    text: str


def load_localdoc() -> list[Line]:
    """442 real handwritten lines. Test only: never train on these."""
    path = hf_hub_download(
        "LocalDoc/azerbaijani-htr-benchmark",
        "lines/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    return [
        Line(
            id=f"{r['page_id']}/{r['line_id']}",
            page=str(r["page_id"]),
            image=Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"),
            text=r["text"],
        )
        for r in pq.read_table(path).to_pylist()
    ]


def load_folder(folder: Path) -> list[Line]:
    """Own crops: <page>/<line>.png|jpg next to a <line>.txt transcription."""
    lines = []
    for img in sorted(folder.rglob("*")):
        if img.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        label = img.with_suffix(".txt")
        if not label.exists():
            raise FileNotFoundError(f"no transcription for {img}")
        rel = img.relative_to(folder)
        lines.append(
            Line(
                str(rel.with_suffix("")),
                str(rel.parent),
                Image.open(img).convert("RGB"),
                label.read_text(encoding="utf-8"),
            )
        )
    if not lines:
        raise FileNotFoundError(f"no line images in {folder}")
    return lines
