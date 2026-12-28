# 005: Machine-drafted transcriptions

- **Status:** done
- **Date:** 2026-12-27

## Question

Are drafts from a large vision-language model good enough to correct, rather than typing from scratch?

## Setup

- Blind test: 50 random LocalDoc benchmark lines, transcribed before the references were opened.
  Lines whose text had been displayed earlier were left out of the draw.
- Then drafts for all 34 `val` pages (878 detected lines).

## Results

| Reader, same 50 lines | CER |
|---|---|
| Drafts | **4.6%** (WER 23.5%) |
| PP-OCRv6 small | 37.9% |
| PaddleOCR-VL-1.6 | 43.0% |
| PP-OCRv6 medium | 44.1% |

- Recall on ə ğ ı İ ö ü ş ç was 94.6%. Many differences are punctuation missing from the reference.
- Known failure: silently correcting the writer's spelling (`irearxiya` became `ierarxiya`).
- `val`: 462 text, 18 title, 96 formula and 302 ignored boxes. 151 are marked `??`: an uncertain
  reading, or a box that needs fixing.

### Second pass

The first pass read one line at a time and left too many readable words as `??`. The second pass
read whole pages, used the surrounding text, and could move, add and delete boxes.

| `val` boxes | First pass | Second pass |
|---|---|---|
| text | 462 | 474 |
| title | 18 | 18 |
| formula | 96 | 98 |
| figure | 0 | 70 |
| ignore | 302 | 102 |
| marked `??` | 151 | 3 |

The accuracy of the second pass has not been measured. Using context can hide more of the writer's
spelling mistakes, so fewer `??` does not mean fewer errors.

### Training pages

The same method on 38 `train` pages, five per notebook (all three from `nb6`): 813 text, 53 title,
86 formula, 66 figure and 257 ignored boxes, 24 marked `??`. Accuracy has not been measured.

## Conclusion

Good enough to correct, not to use as they are. `val` decides which model we choose, so a person must
check every line. Reviewers should watch for spelling that looks *too* correct.
