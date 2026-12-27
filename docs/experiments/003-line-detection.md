# 003: Line detection and page orientation

- **Status:** running
- **Date:** 2026-12-27

## Question

Can stock models find the lines and turn pages upright well enough to pre-draw boxes for labeling?

## Setup

- 294 photos (photo_263 is a graphic, not a page).
- Lines: PP-OCRv6 medium detector, long side 1600 px, then fragments on one written line are merged.
- Orientation: PP-OCRv6 small reads up to 12 of the widest boxes in all four directions. The most
  confident direction wins, weighted by how much text was found.
- Command: `uv run python -m azocr.prepare data/azocr-raw-22mart data/pages-v1 --exclude photo_263`

## Results

Sample of 11 pages, checked by eye: all upright, and nearly all lines boxed. Weak spots are
fractions and chemical formulas (split into pieces) and labels inside drawings (boxed as text).

## Conclusion
