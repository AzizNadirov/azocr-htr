# AzOCR

Finding, testing and improving a small OCR model for handwritten Azerbaijani (Latin script).

## Evaluate

```bash
uv sync --all-extras                 # omit --all-extras to skip PaddleOCR-VL
uv run azocr ppocrv6-small           # LocalDoc benchmark, 442 real lines
uv run azocr ppocrv6-small --data data/mine
uv run pytest
```

Models: `ppocrv6-small`, `ppocrv6-medium`, `paddleocr-vl-1.6`, `paddleocr-vl-1.8`.

For your own pages, crop to lines and store `data/mine/<page>/<line>.png` with the exact
transcription in `<line>.txt` beside it. `data/` and `results/` are git-ignored.

Scoring is case-sensitive, after NFC normalization and whitespace collapsing. Metrics and
per-line predictions go to `results/<dataset>/<model>/`.

## Baselines (no fine-tuning, cropped lines)

LocalDoc/azerbaijani-htr-benchmark, 442 lines from 29 pages:

| Model | CER | WER | Recall on ə ğ ı İ ö ü ş ç | Speed |
|---|---|---|---|---|
| PP-OCRv6 small | 40.9% | 90.9% | 2.2% | 0.011 s/line, CPU |
| PaddleOCR-VL-1.6 | 46.5% | 95.9% | 5.6% | 0.20 s/line, GPU |
| PP-OCRv6 medium | 48.6% | 91.6% | 3.5% | 0.031 s/line, CPU |
| PaddleOCR-VL-1.8 | 48.8% | 95.5% | 5.9% | 0.29 s/line, GPU |

The order changes on the lines that are not in our own photos, see [experiment 001](docs/experiments/001-stock-baselines.md).
The LocalDoc benchmark is for testing only. Never train on it.

More: [documentation](docs/README.md), [experiments](docs/experiments/README.md), [labeling guide](docs/labeling.md).
