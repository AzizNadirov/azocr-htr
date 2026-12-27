import unicodedata

import pytest

from azocr.metrics import score


def test_perfect_and_nfd_equivalent():
    ref = "Şəki şəhəri, İçərişəhər"
    r = score([ref], [unicodedata.normalize("NFD", ref) + " "])
    assert r["cer"] == 0 and r["wer"] == 0 and r["special_recall"] == 1


def test_dotted_and_dotless_i_are_distinct():
    r = score(["ılıq"], ["iliq"])
    assert r["cer"] == 0.5
    assert r["per_letter"]["ı"]["recall"] == 0
    assert r["per_letter"]["ı"]["top_errors"] == [("i", 2)]


def test_corpus_cer_is_micro_averaged():
    assert score(["a", "bbbbbbbbb"], ["x", "bbbbbbbbb"])["cer"] == 0.1


def test_cyrillic_lookalike_counts_as_error():
    r = score(["mən"], ["mәn"])  # hypothesis uses Cyrillic schwa U+04D9
    assert r["cyrillic_chars"] == 1 and r["per_letter"]["ə"]["recall"] == 0


def test_precision_penalises_overuse():
    assert score(["əa"], ["əə"])["per_letter"]["ə"]["precision"] == 0.5


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        score(["a"], [])
