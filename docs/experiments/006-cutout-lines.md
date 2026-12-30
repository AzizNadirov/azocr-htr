# 006: Lines assembled from cut-out handwriting

- **Status:** provisional, waiting for checked labels
- **Date:** 2026-12-30

## Question

1. Do new lines built from pieces of real ones help?
2. Does the `val` score hold for a hand that training has not seen?

## Setup

- `azocr.cutouts` aligns every training line with its text, cuts it between letters and builds new sentences from
  one writer's words and letter groups. 20,000 lines from 823 real ones. Another 10,350 were dropped because the
  recognizer misread more than 30% of their letters.
- PP-OCRv6 small, starting from stage 1 of 004, learning rate 1e-4, one run each. Same limits as in 004:
  unchecked drafts, best step chosen on `val`.
- nb5 and nb9 look like the hand of nb4 (`val`), though they are said to be by someone else. One run leaves them out;
  a control leaves out nb1 and nb2.

## Results

| Training lines | Steps | CER on `val` |
|---|---|---|
| 842 real | 4,000 | 6.6% |
| real and cut-outs, half each | 4,000 | **6.2%** |
| real without nb1, nb2 (642) | 1,500 | 7.2% |
| real without nb5, nb9 (591) | 1,500 | 9.8% |

Resampling pages, 95% intervals: cut-outs change CER by -0.7 to -0.1 points; leaving out nb5 and nb9 instead of
nb1 and nb2 adds 2.2 to 3.0 points. Differences between training seeds were not measured.

## Conclusion

1. Cut-outs seem to help a little.
2. nb5 and nb9 help `val` far more than other notebooks do, so they share its hand or a very similar style. For a
   new writer expect about 10%, not 6%. Report both numbers.
