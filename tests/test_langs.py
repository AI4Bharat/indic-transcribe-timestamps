import json
import os
from collections import Counter
from pathlib import Path

import pytest

from indic_ts.langs import (ALIGNER_LANGS, HEAD_SCRIPT, ITC_LANGS, char_script, coverage,
                            dominant_script, resolve_aligner)

VOCAB = Path(os.environ.get("MODELS_DIR", "/nonexistent"),
             "indic-conformer-600m-multilingual/assets/vocab.json")


def _chars(vocab, lang):
    return set("".join(vocab[lang][1:256]).replace("\u2581", ""))


@pytest.mark.skipif(not VOCAB.exists(), reason="IndicConformer weights not present")
def test_head_scripts_match_vocab():
    vocab = json.loads(VOCAB.read_text())
    assert set(vocab) == set(HEAD_SCRIPT)
    for lang, script in HEAD_SCRIPT.items():
        c = Counter(s for s in map(char_script, _chars(vocab, lang)) if s)
        assert c.most_common(1)[0][0] == script, lang


def test_codes():
    assert set(ALIGNER_LANGS) <= set(ITC_LANGS)
    assert set(ITC_LANGS) - set(ALIGNER_LANGS) == {"bgc", "bhb", "bho", "en", "hne"}


def test_own_head():
    for lang in ALIGNER_LANGS:
        ch = resolve_aligner(lang)
        assert (ch.aligner_lang, ch.approximate) == (lang, False)
    ch = resolve_aligner("hi", "नमस्ते दुनिया")
    assert (ch.aligner_lang, ch.approximate) == ("hi", False)


def test_fallbacks():
    for lang in ("bho", "bgc", "hne"):
        ch = resolve_aligner(lang, "हम घरे जात बानी")
        assert (ch.aligner_lang, ch.approximate) == ("hi", True)
    en = resolve_aligner("en", "hello world")
    assert en.aligner_lang is None and not en.word_timestamps


def test_bhili_script():
    assert resolve_aligner("bhb", "તમે કેમ છો").aligner_lang == "gu"
    assert resolve_aligner("bhb", "तुम कसा आहे").aligner_lang == "hi"  # no vocab: first candidate
    # with vocab coverage, a head covering more of the text wins (ties -> hi)
    vc = {"hi": set("तुमकसाआहे"), "mr": set("तुमकसाआहेळ")}.get
    assert resolve_aligner("bhb", "तुम कसा आहे", vocab_chars=vc).aligner_lang == "hi"
    assert resolve_aligner("bhb", "तुम काळा आहे", vocab_chars=vc).aligner_lang == "mr"
    assert all(resolve_aligner("bhb", t).approximate for t in ("તમે", "तुम", ""))


def test_script_mismatch():
    # Sindhi in Perso-Arabic script; the sd head is Devanagari
    ch = resolve_aligner("sd", "ڪيئن آهيو")
    assert (ch.aligner_lang, ch.approximate) == ("ur", True)
    ch = resolve_aligner("sd", "तव्हां किअं आहियो")
    assert (ch.aligner_lang, ch.approximate) == ("sd", False)
    # Manipuri in Bengali script; the mni head is Meetei Mayek
    assert resolve_aligner("mni", "নুংসিবা").aligner_lang == "bn"
    # a script with no head at all
    assert resolve_aligner("hi", "hello world").aligner_lang is None


def test_override_and_errors():
    assert resolve_aligner("bho", "x", override="mai").aligner_lang == "mai"
    assert resolve_aligner("hi", override="hi").approximate is False
    with pytest.raises(ValueError):
        resolve_aligner("xx")
    with pytest.raises(ValueError):
        resolve_aligner("hi", override="en")


def test_script_helpers():
    assert dominant_script("नमस्ते, hello।") == "DEVANAGARI"
    assert dominant_script("123 ...") is None
    assert coverage("कख", set("क")) == 0.5
    assert coverage("12", set()) == 1.0
