# 004: Fine-tune PP-OCRv6 small vs medium

- **Status:** provisional, waiting for checked labels
- **Date:** 2026-12-30

## Question

After the same training, which model reads unseen handwriting better?

## Setup

- Stage 1: 62,290 lines of LocalDoc/azerbaijani-htr-synthetic (3 of 67 files), 6,000 steps, learning rate 3e-4.
  Letters are stretched to the width of real ones and most lines get squared or lined paper.
- Stage 2: 842 real lines from 38 `train` pages, 1,500 steps, learning rate 1e-4.
- Measured on 489 `val` lines. The best step was also chosen on them, so numbers are slightly too good.
- **All real texts, in `train` and `val`, are drafts nobody has checked.** Both were drafted the same way and
  may share mistakes.
- Output is limited to Latin, Greek, digits and symbols.
- Batches: small 32 and medium 16 in stage 1, both 16 in stage 2. Medium's stage 1 was cut off at step 5,800 by
  a lack of memory; its best step, 5,000, had been saved.

## Results

CER on `val`:

| Model | Original | After stage 1 | After stage 2 |
|---|---|---|---|
| small | 33.7% | 28.0% | 7.1% |
| medium | 35.3% | 28.7% | **6.0%** |

- In stage 1 the error on synthetic lines fell to 2-3% while real lines hardly improved.
- A 300-step trial of stage 1 with the small model gave 24.4%, better than any step of the full run.

## Conclusion

A few hundred real lines help far more than tens of thousands of font lines. Medium is ahead. Repeat with
checked labels before choosing, then use the LocalDoc benchmark once.
