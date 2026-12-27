# Experiment registry

One file per experiment, numbered in order: `NNN-short-name.md`. To add one, copy
[TEMPLATE.md](TEMPLATE.md), take the next number and add a row below. Register it before running,
and keep failed experiments too.

Status is one of: planned, running, done, abandoned.

| # | Experiment | Status | Date | Result |
|---|---|---|---|---|
| 001 | [Stock model baselines](001-stock-baselines.md) | done | 2026-12-27 | No stock model is usable: 41–49% CER |
| 002 | [Benchmark overlap with our photos](002-benchmark-overlap.md) | done | 2026-12-27 | 23 of 29 LocalDoc pages are in our set; held out as test |
| 003 | [Line detection and page orientation](003-line-detection.md) | done | 2026-12-27 | 294 pages, 8,550 pre-drawn lines; no orientation errors in 106 checked |
| 004 | [Fine-tune PP-OCRv6 small vs medium](004-finetune-ppocrv6.md) | planned | | |
| 005 | [Machine-drafted transcriptions](005-draft-transcriptions.md) | done | 2026-12-27 | 4.6% CER on 50 blind lines; `val` drafted, awaiting human review |
