# 001: Stock model baselines

- **Status:** done
- **Date:** 2026-12-27

## Question

How well do stock models read handwritten Azerbaijani lines, and which is the best base for fine-tuning?

## Setup

- Data: LocalDoc/azerbaijani-htr-benchmark, `lines`, 442 lines from 29 pages.
- PP-OCRv6 ran as ONNX on the CPU, PaddleOCR-VL in bfloat16 on an 8 GB RTX 5060 Laptop GPU with the `OCR:` prompt.
- Command: `uv run azocr <model>`
- CER and WER are case-sensitive, after NFC and whitespace normalization.

## Results

| Model | CER, all 442 | CER, 108 lines not in our photos | CER, 334 lines in our photos | WER, all | Recall on ə ğ ı İ ö ü ş ç |
|---|---|---|---|---|---|
| PP-OCRv6 small | **40.9%** | 42.6% | **40.3%** | 90.9% | 2.2% |
| PaddleOCR-VL-1.6 | 46.5% | 56.6% | 43.1% | 95.9% | 5.6% |
| PP-OCRv6 medium | 48.6% | **37.8%** | 52.1% | 91.6% | 3.5% |
| PaddleOCR-VL-1.8 | 48.8% | 48.2% | 49.0% | 95.5% | 5.9% |

- The PP-OCR models never read a handwritten ə correctly (912 in the data). The VL models got 1–2%.
- PP-OCR preprocessing was checked on four rendered printed lines: at most one character wrong.
- Medium loses mostly by dropping text: 78 lines came out under half length, against 20 for small.
- On all 442 lines, small beats each other model in a bootstrap over pages (95% interval above zero).

## Conclusion

No stock model is usable. Small versus medium is open, because the order flips between the two
subsets. Fine-tune both in 004. The split by overlap comes from 002.
