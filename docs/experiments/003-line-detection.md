# 003: Line detection and page orientation

- **Status:** done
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

Full run: 294 pages, 8,550 boxes. 95 pages needed turning (68 by 90, 7 by 180, 20 by 270 degrees
counter-clockwise). All 95, and the 11 unturned pages with the lowest margin, were checked by eye:
no wrong orientation. The boxes were not scored, because we have no box labels yet.

## Conclusion

Good enough to pre-draw boxes for labeling. Once `val` is labeled, measure the detector against the
corrected boxes.
