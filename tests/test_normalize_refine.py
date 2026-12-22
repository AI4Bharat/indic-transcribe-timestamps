import math

import numpy as np

from indic_ts.normalize import normalize_word, split_words
from indic_ts.pipeline import WordTiming, _interpolate
from indic_ts.refine import refine_spans

HI_CHARS = set("कखगघचछजझटठडढणतथदधनपफबभमयरलवशषसहािीुूेैोौंँः़्अआइईउऊएऐओऔ")


def test_normalize_strips_punct_digits_latin():
    assert normalize_word("है।", HI_CHARS) == "है"
    assert normalize_word("(नमस्ते),", HI_CHARS) == "नमस्ते"
    assert normalize_word("123", HI_CHARS) == ""
    assert normalize_word("COVID", HI_CHARS) == ""
    assert normalize_word("॥", HI_CHARS) == ""


def test_normalize_decomposes_precomposed_nukta():
    # U+095B (ज़ precomposed) -> ज + ़ under NFC, matching the aligner vocab
    assert normalize_word("\u095Bरा", HI_CHARS) == "ज\u093Cरा"


def test_normalize_drops_zero_width_joiners():
    assert normalize_word("क्\u200Dष", HI_CHARS) == "क्ष"


def test_split_words_keeps_original_and_index():
    ws = split_words("मैंने 5 किलो लिया।", HI_CHARS)
    assert [w.original for w in ws] == ["मैंने", "5", "किलो", "लिया।"]
    assert [w.norm for w in ws] == ["मैंने", "", "किलो", "लिया"]
    assert [w.index for w in ws] == [0, 1, 2, 3]


def _wt(word, s, e, interp=False):
    nan = float("nan")
    return WordTiming(word, nan if interp else s, nan if interp else e, None if interp else -0.1, interp)


def test_interpolate_between_neighbours_by_length():
    ws = [_wt("a", 0.0, 1.0), _wt("12", 0, 0, True), _wt("3456", 0, 0, True), _wt("b", 4.0, 5.0)]
    _interpolate(ws, 0.0, 6.0)
    assert ws[1].start == 1.0 and math.isclose(ws[1].end, 2.0) and math.isclose(ws[2].end, 4.0)


def test_interpolate_edges_and_duplicates():
    ws = [_wt("x", 0, 0, True), _wt("y", 2.0, 3.0), _wt("x", 0, 0, True)]
    _interpolate(ws, 1.0, 5.0)
    assert (ws[0].start, ws[0].end) == (1.0, 2.0)
    assert (ws[2].start, ws[2].end) == (3.0, 5.0)


def _tone_wav(segments, total, sr=16000):
    t = np.arange(int(total * sr)) / sr
    w = np.zeros_like(t, dtype=np.float32)
    for a, b in segments:
        m = (t >= a) & (t < b)
        w[m] = 0.5 * np.sin(2 * np.pi * 200 * t[m])
    return w


def test_refine_extends_into_voiced_gap_and_keeps_silence():
    # speech 0.5-1.4 (word 1), silence 1.4-2.0, speech 2.0-3.0 (word 2)
    wav = _tone_wav([(0.5, 1.4), (2.0, 3.0)], 4.0)
    spans = [(0.6, 0.9), (2.2, 2.5)]  # peaky CTC spans
    (s1, e1), (s2, e2) = refine_spans(spans, wav)
    assert abs(e1 - 1.4) <= 0.02  # end extended to end of speech
    assert abs(s2 - 2.0) <= 0.02  # start moved back to speech onset
    assert abs(s1 - 0.5) <= 0.02 and abs(e2 - 3.0) <= 0.02  # edges
    assert e1 < s2  # pause preserved


def test_refine_fully_voiced_gap_goes_to_previous_word():
    wav = _tone_wav([(0.0, 3.0)], 4.0)  # needs some silence to set the noise floor
    (s1, e1), (s2, e2) = refine_spans([(0.5, 0.8), (1.6, 2.0)], wav, max_edge_s=0.0)
    assert e1 == s2 == 1.6


def test_refine_no_dynamic_range_leaves_spans_unchanged():
    wav = _tone_wav([(0.0, 3.0)], 3.0)  # no silence anywhere: treated as all-noise
    spans = [(0.5, 0.8), (1.6, 2.0)]
    assert refine_spans(spans, wav) == spans


def test_refine_never_shrinks_or_overlaps():
    rng = np.random.default_rng(1)
    wav = (rng.standard_normal(16000 * 5) * 0.01).astype(np.float32)
    spans = [(0.4, 0.6), (0.8, 1.2), (1.2, 1.3), (2.0, 2.8)]
    new = refine_spans(spans, wav)
    for (a, b), (c, d) in zip(spans, new):
        assert c <= a + 1e-9 and d >= b - 1e-9
    for (a, b), (c, d) in zip(new, new[1:]):
        assert b <= c + 1e-9


def test_strip_optional_marks():
    from indic_ts.normalize import strip_optional_marks
    assert strip_optional_marks("آیُرویدِک") == "آیرویدک"  # damma, kasra removed
    assert strip_optional_marks("زیادٕ") == "زیاد"  # Kashmiri hamza below
    assert strip_optional_marks("नमस्ते") == "नमस्ते"  # Indic marks are never touched


def test_word_internal_apostrophe_kept_if_in_vocab():
    from indic_ts.normalize import normalize_word
    with_ap = set("कियां'")
    assert normalize_word("कि'यां", with_ap) == "कि'यां"
    assert normalize_word("'कियां'", with_ap) == "कियां"  # edges: stripped
    assert normalize_word("कि'यां", set("कियां")) == "कियां"  # not in vocab: stripped
    assert normalize_word("कि।यां", set("कियां।")) == "कियां"  # danda never kept
