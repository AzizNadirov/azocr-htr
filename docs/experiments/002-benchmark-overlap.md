# 002: Benchmark overlap with our photos

- **Status:** done
- **Date:** 2026-12-27

## Question

Can LocalDoc's benchmark be a fair test for a model trained on our photos?

## Setup

SIFT keypoint matching with a RANSAC homography, each of the 29 benchmark pages against our 295 images.

## Results

- 23 pages (page007 to page029, 334 lines) match one of our photos with 1,255 to 1,920 inlier
  keypoints. The best score for any non-matching pair was 34.
- 6 pages (page001 to page006, 108 lines) have no match.

## Conclusion

- The 23 matching photos are `split=test` in `labeling/pages-v1.csv` and must never be trained on.
- Other pages by the same writers stay in training. The 334 lines therefore measure new pages by
  **known** writers. Always report them separately from the 108 lines.
- Whether the 108 lines come from writers we don't have is likely but unconfirmed.
- `split=val` is one whole notebook (nb4-geometry) with no pages in training.
- The groups in the CSV were assigned by eye from thumbnails and need confirming.
