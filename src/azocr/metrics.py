"""Scoring for Azerbaijani line recognition. Case-sensitive, NFC, whitespace-collapsed."""

import re
import unicodedata
from collections import Counter

SPECIAL = "əƏğĞıİöÖüÜşŞçÇ"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def is_cyrillic(ch: str) -> bool:
    return "\u0400" <= ch <= "\u04ff"


def score(refs: list[str], hyps: list[str]) -> dict:
    """Corpus-level (micro-averaged) metrics over paired lines."""
    # Imported here, so the review page runs without it.
    from rapidfuzz.distance import Levenshtein

    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} hypotheses")
    char_err = chars = word_err = words = exact = cyr = 0
    total: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    produced: Counter[str] = Counter()
    confused: Counter[tuple[str, str]] = Counter()

    for ref, hyp in zip(map(normalize, refs), map(normalize, hyps), strict=True):
        ops = Levenshtein.opcodes(ref, hyp)
        char_err += Levenshtein.distance(ref, hyp)
        chars += len(ref)
        word_err += Levenshtein.distance(ref.split(), hyp.split())
        words += len(ref.split())
        exact += ref == hyp
        cyr += sum(map(is_cyrillic, hyp))
        total.update(c for c in ref if c in SPECIAL)
        produced.update(c for c in hyp if c in SPECIAL)
        for op in ops:
            r, h = ref[op.src_start : op.src_end], hyp[op.dest_start : op.dest_end]
            if op.tag == "equal":
                correct.update(c for c in r if c in SPECIAL)
            elif op.tag == "replace":
                confused.update(zip(r, h, strict=True))
            elif op.tag == "delete":
                confused.update((c, "") for c in r)

    n_special = sum(total.values())
    return {
        "lines": len(refs),
        "cer": char_err / chars if chars else 0.0,
        "wer": word_err / words if words else 0.0,
        "exact_lines": exact / len(refs) if refs else 0.0,
        "special_recall": sum(correct.values()) / n_special if n_special else 0.0,
        "cyrillic_chars": cyr,
        "per_letter": {
            c: {
                "n": total[c],
                "recall": correct[c] / total[c] if total[c] else None,
                "precision": correct[c] / produced[c] if produced[c] else None,
                "top_errors": [
                    (h or "∅", k) for (r, h), k in confused.most_common() if r == c
                ][:3],
            }
            for c in SPECIAL
        },
    }
