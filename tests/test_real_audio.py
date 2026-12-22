"""Tests on real audio with both models. Opt-in (needs GPU + weights, ~1 min):

    RUN_MODEL_TESTS=1 CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m pytest -q tests/test_real_audio.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1" or not (SAMPLES / "hi_ivr_00.wav").exists(),
    reason="set RUN_MODEL_TESTS=1 (needs GPU, model weights and data/samples)")


@pytest.fixture(scope="module")
def pipe():
    from indic_ts.pipeline import Pipeline
    return Pipeline()


def _load(stem):
    w, sr = sf.read(SAMPLES / f"{stem}.wav", dtype="float32")
    assert sr == 16000
    return w


def _speech_onset(x, a, sr=16000):
    seg = x[int(a * sr):]
    hop = sr // 100
    n = len(seg) // hop
    db = 20 * np.log10(np.sqrt((seg[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    return a + np.argmax(db > db.max() - 40) / 100


def check_invariants(tr):
    words = tr.words
    assert [w.word for w in words] == tr.text.split(), "every word exactly once, in order"
    for w in words:
        assert 0 <= w.start <= w.end <= tr.duration + 1e-6, w
    for a, b in zip(words, words[1:]):
        assert a.end <= b.start + 1e-6, (a, b)
    # segments (M5): made of their words, within the length limits unless a single word
    from indic_ts.pipeline import SegmentOptions, display_len
    opts = SegmentOptions()
    for s in tr.segments:
        assert s.words and s.text == " ".join(w.word for w in s.words)
        assert (s.start, s.end) == (s.words[0].start, s.words[-1].end)
        if len(s.words) > 1:
            assert s.end - s.start <= opts.max_duration + 1e-6, s.text
            assert display_len(s.text) <= opts.max_chars, s.text


@pytest.mark.parametrize("stem", ["hi_ivr_04", "mr_ivr_00", "ta_ivr_00", "bn_ivr_00"])
def test_invariants_short_clips(pipe, stem):
    lang = json.loads((SAMPLES / f"{stem}.json").read_text())["lang"]
    tr = pipe.run(_load(stem), lang)
    check_invariants(tr)
    assert tr.text == pipe.asr.transcribe_chunk(_load(stem), lang)  # text untouched


@pytest.mark.parametrize("a,b,lang", [("hi_ivr_00", "hi_ivr_01", "hi"), ("hi_ivr_02", "hi_ivr_04", "hi"),
                                      ("mr_ivr_01", "mr_ivr_02", "mr"), ("ta_ivr_00", "ta_ivr_02", "ta"),
                                      ("bn_ivr_01", "bn_ivr_03", "bn")])
def test_splice_first_word_of_second_clip(pipe, a, b, lang):
    """Two clips joined by 1.0 s of silence: clip 2's first word must start within
    0.15 s of its speech onset."""
    xa, xb = _load(a), _load(b)
    x = np.concatenate([xa, np.zeros(16000, np.float32), xb])
    tB = len(xa) / 16000 + 1.0
    tr = pipe.run(x, lang)
    check_invariants(tr)
    n_a = len(pipe.asr.transcribe_chunk(xa, lang).split())
    first_b = tr.words[n_a]
    onset = _speech_onset(x, tB)
    assert abs(first_b.start - onset) <= 0.15, (first_b, onset)


@pytest.mark.skipif(not (SAMPLES / "hi_ivr_long.wav").exists(), reason="no long sample")
def test_long_file_invariants_and_text(pipe):
    """Same chunks as the model's own long-form path; text agrees with
    long_form.transcribe_long. Not exact equality: ITC's bf16 GPU decoding is not
    run-to-run deterministic (transcribe_long gave 3 distinct outputs in 4 identical
    runs, e.g. 'चल कर' vs 'चलकर')."""
    import difflib
    import sys
    sys.path.insert(0, str(pipe.asr.model_dir))
    from long_form import transcribe_long
    from indic_ts.audio import load_audio
    path = SAMPLES / "hi_ivr_long.wav"
    tr = pipe.run(path, "hi")
    check_invariants(tr)
    expected = [(a, b) for a, b in pipe.asr.split_on_silence(load_audio(path)) if b - a >= 1600]
    assert [(round(a / 16000, 3), round(b / 16000, 3)) for a, b in expected] == \
           [(c["start"], c["end"]) for c in tr.chunks]
    ref = transcribe_long(pipe.asr.model, str(path), lang="hi").split()
    assert difflib.SequenceMatcher(None, tr.text.split(), ref).ratio() >= 0.98


ALL_LANG_CLIPS = sorted(p.stem for p in SAMPLES.glob("*_ivr_00.wav"))


@pytest.mark.parametrize("stem", ALL_LANG_CLIPS)
def test_every_language_own_head(pipe, stem):
    """M4: each IndicConformer language aligns with its own head, nothing dropped."""
    lang = stem.split("_ivr_")[0]
    tr = pipe.run(_load(stem), lang)
    check_invariants(tr)
    assert (tr.aligner_lang, tr.approximate, tr.word_timestamps) == (lang, False, True)
    assert not any(w.interpolated for w in tr.words), [w for w in tr.words if w.interpolated]


@pytest.mark.skipif(not (SAMPLES / "ks_ivr_01.wav").exists(), reason="no ks sample")
def test_fast_kashmiri_falls_back_to_stripped_marks(pipe):
    """ks_ivr_01: 63 tokens for 62 frames with diacritics; aligns after stripping them."""
    tr = pipe.run(_load("ks_ivr_01"), "ks")
    check_invariants(tr)
    assert not any(w.interpolated for w in tr.words)


def test_unpromptable_languages_rejected(pipe):
    for lang in ("bgc", "hne"):
        with pytest.raises(ValueError, match="prompt token"):
            pipe.run(_load("hi_ivr_04"), lang)


def test_fallback_heads(pipe):
    x = _load("hi_ivr_04")
    for lang in ("bho", "bhb"):  # Hindi audio: the transcript is Devanagari -> hi head
        tr = pipe.run(x, lang)
        check_invariants(tr)
        assert (tr.aligner_lang, tr.approximate) == ("hi", True)
    tr = pipe.run(x, "en")
    assert tr.aligner_lang is None and not tr.word_timestamps and tr.words == []
    assert tr.segments and all(0 <= s.start < s.end <= tr.duration for s in tr.segments)
    d = tr.to_dict()
    assert d["word_timestamps"] is False and d["segments"][0]["words"] == []


def test_itc_no_prompt_constant_matches_tokenizer(pipe):
    from indic_ts.langs import ITC_NO_PROMPT
    assert set(pipe.asr.unsupported) == ITC_NO_PROMPT
