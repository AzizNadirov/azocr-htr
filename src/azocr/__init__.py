import argparse
import json
import time
from pathlib import Path


def main() -> None:
    from azocr.data import load_folder, load_localdoc
    from azocr.metrics import score
    from azocr.recognizers import MODELS

    p = argparse.ArgumentParser(description="Score a line recognizer on handwritten Azerbaijani")
    p.add_argument("model", choices=MODELS)
    p.add_argument("--data", default="localdoc", help="'localdoc' or a folder of line crops")
    p.add_argument("--limit", type=int, help="first N lines only, for a smoke test")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    lines = load_localdoc() if args.data == "localdoc" else load_folder(Path(args.data))
    lines = lines[: args.limit]
    model = MODELS[args.model]()
    start = time.perf_counter()
    hyps = model([x.image for x in lines])
    seconds = time.perf_counter() - start

    result = score([x.text for x in lines], hyps) | {"seconds_per_line": seconds / len(lines)}
    tag = args.model + (f"-first{args.limit}" if args.limit else "")
    out = args.out / Path(args.data).name / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for x, h in zip(lines, hyps, strict=True):
            f.write(json.dumps({"id": x.id, "ref": x.text, "hyp": h}, ensure_ascii=False) + "\n")

    print(
        f"{args.model}: {result['lines']} lines  CER {result['cer']:.2%}  WER {result['wer']:.2%}"
        f"  special-letter recall {result['special_recall']:.2%}"
        f"  Cyrillic {result['cyrillic_chars']}  {result['seconds_per_line']:.3f} s/line"
    )
