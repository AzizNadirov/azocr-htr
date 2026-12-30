"""Fine-tune a PP-OCRv6 line recognizer (needs the `vl` extra and a GPU).

python -m azocr.train small --synthetic data/htr-synthetic --val data/lines/val --steps 6000 --out results/runs/small-synth
python -m azocr.train small --init results/runs/small-synth --lines data/lines/train --val ... --out ...

Writes model.pt (last step), best.pt (lowest CER on --val) and log.jsonl.
"""

import argparse
import io
import itertools
import json
import math
import random
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.nn import functional as F

from azocr.data import load_folder
from azocr.metrics import normalize, score
from azocr.recognizers import PPOCR

HEIGHT, MAX_WIDTH = PPOCR.HEIGHT, 1600
STRIDE = 8  # input pixels per output step
SYNTHETIC_VAL = 500  # last rows of the last file, never trained on


def usable(char: str) -> bool:
    """Blank, Latin, Greek, digits and symbols. Drops Chinese, Cyrillic and other scripts."""
    if any(ord(c) >= 0x2E80 for c in char):
        return False
    return all(not c.isalpha() or unicodedata.name(c, "").split()[0] in {"LATIN", "GREEK"} for c in char)


class Recognizer(torch.nn.Module):
    """PP-OCRv6 returning logits, where transformers returns softmax."""

    def __init__(self, size: str, init: Path | None = None):
        import yaml
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForTextRecognition

        super().__init__()
        repo = f"PaddlePaddle/PP-OCRv6_{size}_rec"
        self.net = AutoModelForTextRecognition.from_pretrained(f"{repo}_safetensors")
        with open(hf_hub_download(f"{repo}_onnx", "inference.yml"), encoding="utf-8") as f:
            chars = yaml.safe_load(f)["PostProcess"]["character_dict"]
        charset = ["", *map(str, chars), " "]  # index 0 is the CTC blank
        keep = [i for i, c in enumerate(charset) if usable(c)]
        old, new = self.net.head.head, torch.nn.Linear(self.net.head.head.in_features, len(keep))
        new.weight.data, new.bias.data = old.weight.data[keep].clone(), old.bias.data[keep].clone()
        self.net.head.head = new
        self.charset = [charset[i] for i in keep]
        self.index = {c: i for i, c in enumerate(self.charset) if i}
        if init:
            self.net.load_state_dict(torch.load(init / "best.pt", map_location="cpu", weights_only=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.net.model(x).last_hidden_state
        return self.net.head.head(self.net.head.encoder(features).last_hidden_state)

    def encode(self, text: str) -> list[int] | None:
        """Class ids, or None if the model has no class for a character."""
        ids = [self.index.get(c) for c in text.replace("„", "“")]
        return None if None in ids else ids

    @torch.no_grad()
    def read(self, images: list[Image.Image]) -> list[str]:
        self.eval()
        texts = []
        for image in images:  # one at a time, so padding never changes a result
            x = torch.from_numpy(to_array(image, PPOCR.MAX_WIDTH))
            x = F.pad(x, (0, max(0, PPOCR.MIN_WIDTH - x.shape[-1])))[None].to(self.net.device)
            ids = self(x)[0].argmax(-1).cpu().numpy()
            keep = (ids != 0) & np.insert(ids[1:] != ids[:-1], 0, True)
            texts.append("".join(self.charset[i] for i in ids[keep]))
        return texts


def to_array(image: Image.Image, max_width: int = MAX_WIDTH) -> np.ndarray:
    width = max(1, min(math.ceil(HEIGHT * image.width / image.height), max_width))
    rgb = np.asarray(image.convert("RGB").resize((width, HEIGHT), Image.Resampling.BILINEAR))
    return rgb[:, :, ::-1].astype(np.float32).transpose(2, 0, 1) / 127.5 - 1  # BGR


def augment(image: Image.Image, rng: random.Random) -> Image.Image:
    """Small changes of slant, margins, width, light and focus for real lines."""
    w, h = image.size
    fill = tuple(int(v) for v in np.median(np.asarray(image.convert("RGB")).reshape(-1, 3), axis=0))
    angle, shear = rng.uniform(-0.16, 0.16) * h / w, rng.uniform(-0.25, 0.25)
    dy, zoom = rng.uniform(-0.08, 0.08) * h, rng.uniform(0.95, 1.12)
    matrix = (1, shear, -shear * h / 2, angle, zoom, dy - (zoom - 1) * h / 2 - angle * w / 2)
    image = image.convert("RGB").transform(
        (w, h), Image.Transform.AFFINE, matrix, Image.Resampling.BILINEAR, fillcolor=fill
    )
    image = image.resize((max(1, round(w * rng.uniform(0.85, 1.2))), h), Image.Resampling.BILINEAR)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.75, 1.2))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.7, 1.3))
    return image.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2))) if rng.random() < 0.3 else image


def like_notebooks(image: Image.Image, chars: int, rng: random.Random | None) -> Image.Image:
    """Synthetic lines have small, narrow letters. Trim the margins and stretch them to the width of real ones.

    Without rng the result is fixed and plain, for evaluation.
    """
    image = image.convert("RGB")
    grey = np.asarray(image.convert("L")).astype(int)
    rows = (abs(grey - np.median(grey)) > 40).sum(1).cumsum()
    if rows[-1]:
        top, bottom = np.searchsorted(rows, [0.01 * rows[-1], 0.99 * rows[-1]])
        pad = 2 + (bottom - top) // 10
        image = image.crop((0, max(0, top - pad), image.width, min(image.height, bottom + pad + 1)))
    pitch = rng.uniform(12, 24) if rng else 16  # pixels per character at model height
    width = max(pitch * chars, HEIGHT * image.width / image.height)
    image = image.resize(
        (max(1, round(min(width, MAX_WIDTH) * image.height / HEIGHT)), image.height), Image.Resampling.BICUBIC
    )
    if rng and rng.random() < 0.6:  # squared or lined paper
        x = np.asarray(image).astype(np.float32)
        cell, shade = image.height * rng.uniform(0.3, 0.9), rng.uniform(0.6, 0.92)
        thick = max(1, round(image.height / 40))
        lines = [(0, image.height)] + ([(1, image.width)] if rng.random() < 0.8 else [])
        for axis, size in lines:
            for at in np.arange(rng.uniform(0, cell), size, cell).astype(int):
                x[(slice(at, at + thick), slice(None)) if axis == 0 else (slice(None), slice(at, at + thick))] *= shade
        image = Image.fromarray(x.astype(np.uint8))
    return augment(image, rng) if rng else image


def fits(ids: list[int], width: int) -> bool:
    """CTC needs a step per character and one more between equal neighbours."""
    return len(ids) + sum(a == b for a, b in itertools.pairwise(ids)) <= width // STRIDE


def on_disk(path: Path):
    """The images and texts of a Parquet file, read from disk when needed instead of kept in memory."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    cache = path.with_suffix(".arrow")
    if not cache.exists():
        part = cache.with_suffix(".part")
        with pq.ParquetFile(path) as f:
            schema = pa.schema([f.schema_arrow.field(c) for c in ("image", "text")])
            with pa.ipc.new_file(part, schema) as out:
                for batch in f.iter_batches(500, columns=["image", "text"]):
                    out.write_table(pa.Table.from_batches([batch]).cast(schema))
        part.rename(cache)
    return pa.ipc.open_file(pa.memory_map(str(cache))).read_all()


class Lines(torch.utils.data.Dataset):
    """(image, ids) from synthetic Parquet files, line crops, or half of each. Unusable rows give None."""

    def __init__(self, model: Recognizer, synthetic: Path | None, folder: Path | None):
        self.encode, self.real = model.encode, load_folder(folder) if folder else []
        files = sorted(synthetic.rglob("train-*.parquet")) if synthetic else []
        self.tables = [on_disk(f) for f in files]
        self.cutouts = ["cutouts" in f.name for f in files]  # already look like notebooks
        rows = [(t, r) for t, table in enumerate(self.tables) for r in range(table.num_rows)]
        self.held_out, self.rows = rows[-SYNTHETIC_VAL:], rows[:-SYNTHETIC_VAL]
        if self.real:
            self.rows += [(-1, i) for i in range(len(self.real))] * max(1, len(self.rows) // len(self.real))

    def synthetic(self, t: int, r: int) -> tuple[Image.Image, str]:
        row = self.tables[t]
        return Image.open(io.BytesIO(row["image"][r].as_py()["bytes"])), row["text"][r].as_py()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        t, r = self.rows[i]
        if t < 0:
            image, text = augment(self.real[r].image, random.Random()), self.real[r].text
        else:
            image, text = self.synthetic(t, r)
            rng = random.Random()
            image = augment(image, rng) if self.cutouts[t] else like_notebooks(image, len(text), rng)
        ids, x = self.encode(normalize(text)), to_array(image)
        return (x, ids) if ids and fits(ids, x.shape[-1]) else None


def collate(items):
    items = [i for i in items if i]
    width = max([PPOCR.MIN_WIDTH, *(x.shape[-1] for x, _ in items)])
    width = math.ceil(width / 32) * 32
    batch = np.zeros((len(items), 3, HEIGHT, width), np.float32)
    for b, (x, _) in zip(batch, items, strict=True):
        b[:, :, : x.shape[-1]] = x
    return (
        torch.from_numpy(batch),
        torch.tensor([math.ceil(x.shape[-1] / STRIDE) for x, _ in items]),
        torch.tensor([i for _, ids in items for i in ids]),
        torch.tensor([len(ids) for _, ids in items]),
    )


class Shuffled(torch.utils.data.Sampler):
    def __init__(self, n: int, total: int, seed: int):
        self.n, self.total, self.seed = n, total, seed

    def __len__(self) -> int:
        return self.total

    def __iter__(self):
        rng, sent = np.random.default_rng(self.seed), 0
        while sent < self.total:
            for i in rng.permutation(self.n)[: self.total - sent]:
                yield int(i)
                sent += 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("size", choices=["small", "medium"])
    p.add_argument("--init", type=Path, help="earlier run to start from")
    p.add_argument("--synthetic", type=Path)
    p.add_argument("--lines", type=Path, help="folder of line crops to train on")
    p.add_argument("--val", type=Path, required=True, help="folder of line crops for choosing best.pt")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--every", type=int, default=1000, help="steps between evaluations")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="new folder")
    args = p.parse_args()
    if not (args.synthetic or args.lines):
        p.error("give --synthetic, --lines or both")
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)

    model = Recognizer(args.size, args.init).cuda()
    data = Lines(model, args.synthetic, args.lines)
    val = load_folder(args.val)
    held_out = [(like_notebooks(i, len(s), None), s) for i, s in (data.synthetic(t, r) for t, r in data.held_out)]
    loader = torch.utils.data.DataLoader(
        data,
        args.batch,
        sampler=Shuffled(len(data), args.steps * args.batch, args.seed),
        num_workers=6,
        collate_fn=collate,
        pin_memory=True,
        persistent_workers=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps, pct_start=0.1)

    def log(**row) -> None:
        with open(args.out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(row, flush=True)

    best = math.inf

    def evaluate(step: int) -> None:
        nonlocal best
        hyps = model.read([x.image for x in val])
        row = {"step": step, "val_cer": score([x.text for x in val], hyps)["cer"]}
        if held_out:
            row["synthetic_cer"] = score([t for _, t in held_out], model.read([i for i, _ in held_out]))["cer"]
        if row["val_cer"] < best:
            best = row["val_cer"]
            torch.save(model.net.state_dict(), args.out / "best.pt")
            (args.out / "val.jsonl").write_text(
                "".join(
                    json.dumps({"id": x.id, "ref": x.text, "hyp": h}, ensure_ascii=False) + "\n"
                    for x, h in zip(val, hyps, strict=True)
                ),
                "utf-8",
            )
        log(**row)

    log(args=vars(args), rows=len(data), val=len(val))
    evaluate(0)
    model.train()
    start, losses = time.perf_counter(), []
    for step, (x, widths, targets, lengths) in enumerate(loader, 1):
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x.cuda(non_blocking=True))
        steps = logits.shape[1]
        logp = logits.float().log_softmax(-1).transpose(0, 1)
        loss = F.ctc_loss(logp, targets.cuda(), widths.clamp(max=steps), lengths, zero_infinity=True)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
        if step % 100 == 0:
            mean = torch.stack(losses).mean().item()
            losses.clear()
            if not math.isfinite(mean):
                raise SystemExit(f"loss is {mean} at step {step}")
            memory = torch.cuda.max_memory_reserved() / 2**30
            log(
                step=step,
                loss=round(mean, 4),
                minutes=round((time.perf_counter() - start) / 60, 2),
                gb=round(memory, 2),
            )
        if step % args.every == 0 or step == args.steps:
            evaluate(step)
            model.train()
    torch.save(model.net.state_dict(), args.out / "model.pt")


if __name__ == "__main__":
    main()
