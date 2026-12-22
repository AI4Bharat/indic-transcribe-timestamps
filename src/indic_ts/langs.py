"""Language mapping between Indic-Transcribe-Core (ASR) and IndicConformer (aligner).

ITC knows 27 language codes; IndicConformer has CTC heads for 22 of them, with the same
spelling. The rest fall back to a related head (approved by the user, 2026-12-22):

    bho (Bhojpuri), bgc (Haryanvi), hne (Chhattisgarhi) -> hi        approximate
        (bgc/hne: ITC lists them but the shipped checkpoint has no prompt token for
        them, so asr.IndicTranscribeASR rejects them before this mapping is reached)
    bhb (Bhili) -> head matching the transcript's script             approximate
                   (Devanagari: hi, or mr if mr covers more of the text; Gujarati: gu)
    en (English) -> no head: segment-level timestamps only

A head can only align text in its own script, and two IndicConformer heads use a
script that ITC might not write: Sindhi (sd) is Devanagari and Manipuri (mni) is
Meetei Mayek. When the transcript's script differs from the head's, we fall back to
the default head of the transcript's script (e.g. Perso-Arabic Sindhi -> ur, whose
vocab includes the Sindhi-specific letters) and mark the result approximate.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Collection

#: indic_transcribe.LANGUAGES (checked against the model code in asr.IndicTranscribeASR)
ITC_LANGS = (
    "as", "bgc", "bhb", "bho", "bn", "brx", "doi", "en", "gu", "hi", "hne",
    "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa",
    "sat", "sd", "ta", "te", "ur",
)

#: Listed by ITC but without a prompt token in the shipped checkpoint (M4): ITC can't
#: transcribe them. asr.IndicTranscribeASR derives the same set from the tokenizer;
#: this copy lets the CLI reject them before loading models. Kept rejected (user, 2026-12-22).
ITC_NO_PROMPT = frozenset({"bgc", "hne"})

#: IndicConformer CTC heads and the script each head's vocab is written in
#: (verified against assets/vocab.json by tests/test_langs.py).
HEAD_SCRIPT = {
    "as": "BENGALI", "bn": "BENGALI", "brx": "DEVANAGARI", "doi": "DEVANAGARI",
    "gu": "GUJARATI", "hi": "DEVANAGARI", "kn": "KANNADA", "kok": "DEVANAGARI",
    "ks": "ARABIC", "mai": "DEVANAGARI", "ml": "MALAYALAM", "mni": "MEETEI",
    "mr": "DEVANAGARI", "ne": "DEVANAGARI", "or": "ORIYA", "pa": "GURMUKHI",
    "sa": "DEVANAGARI", "sat": "OL", "sd": "DEVANAGARI", "ta": "TAMIL",
    "te": "TELUGU", "ur": "ARABIC",
}
ALIGNER_LANGS = tuple(sorted(HEAD_SCRIPT))

#: ITC languages without a head, aligned with a related one (approximate).
DIALECT_FALLBACK = {"bho": "hi", "bgc": "hi", "hne": "hi"}

#: ITC languages that get no word timestamps at all.
NO_WORD_TIMESTAMPS = frozenset({"en"})

#: Head to use for text in a given script when the language's own head can't be used.
#: Candidates are tried in order; the one covering most of the text's letters wins
#: (ties go to the first).
SCRIPT_HEADS = {
    "DEVANAGARI": ("hi", "mr"),
    "BENGALI": ("bn", "as"),
    "GUJARATI": ("gu",),
    "GURMUKHI": ("pa",),
    "ORIYA": ("or",),
    "TAMIL": ("ta",),
    "TELUGU": ("te",),
    "KANNADA": ("kn",),
    "MALAYALAM": ("ml",),
    "ARABIC": ("ur", "ks"),
    "MEETEI": ("mni",),
    "OL": ("sat",),
}

#: Bhili: only these scripts are expected (approved mapping).
BHILI_SCRIPTS = ("DEVANAGARI", "GUJARATI")


@dataclass(frozen=True)
class AlignerChoice:
    lang: str  # the ASR language
    aligner_lang: str | None  # IndicConformer head; None -> no word timestamps
    approximate: bool
    reason: str

    @property
    def word_timestamps(self) -> bool:
        return self.aligner_lang is not None


def char_script(ch: str) -> str | None:
    """First word of the Unicode name of a letter or mark ('DEVANAGARI', 'ARABIC', ...)."""
    if unicodedata.category(ch)[0] not in "LM":
        return None
    name = unicodedata.name(ch, "")
    return name.split()[0] if name else None


def dominant_script(text: str) -> str | None:
    """Most common script among the letters/marks of ``text`` (None if it has none)."""
    c = Counter(s for s in map(char_script, unicodedata.normalize("NFC", text)) if s)
    return c.most_common(1)[0][0] if c else None


def coverage(text: str, chars: Collection[str]) -> float:
    """Fraction of the letters/marks of ``text`` (NFC) that are in ``chars``.
    1.0 for text without letters."""
    letters = [ch for ch in unicodedata.normalize("NFC", text) if char_script(ch)]
    if not letters:
        return 1.0
    return sum(ch in chars for ch in letters) / len(letters)


def _best_head(script: str, text: str, vocab_chars: Callable[[str], Collection[str]] | None) -> str | None:
    cands = SCRIPT_HEADS.get(script, ())
    if not cands:
        return None
    if vocab_chars is None or not text:
        return cands[0]
    return max(cands, key=lambda h: (coverage(text, vocab_chars(h)), -cands.index(h)))


def resolve_aligner(
    lang: str,
    text: str = "",
    vocab_chars: Callable[[str], Collection[str]] | None = None,
    override: str | None = None,
) -> AlignerChoice:
    """Pick the IndicConformer head for ASR language ``lang`` and transcript ``text``.

    ``vocab_chars``: head -> characters in its vocab (IndicConformerCTC.vocab_chars);
    used to choose between heads of the same script.
    ``override``: force a head (approximate unless it equals ``lang``).
    """
    if lang not in ITC_LANGS:
        raise ValueError(f"unknown language {lang!r}; expected one of {ITC_LANGS}")
    if override is not None:
        if override not in HEAD_SCRIPT:
            raise ValueError(f"no IndicConformer head {override!r}; have {ALIGNER_LANGS}")
        return AlignerChoice(lang, override, override != lang, "user override")
    if lang in NO_WORD_TIMESTAMPS:
        return AlignerChoice(lang, None, False, f"no aligner head for {lang!r}: segment times only")

    script = dominant_script(text)
    if lang in DIALECT_FALLBACK:
        head, why = DIALECT_FALLBACK[lang], f"no head for {lang!r}; related head"
    elif lang == "bhb":
        if script in BHILI_SCRIPTS:
            head = _best_head(script, text, vocab_chars)
            why = f"no head for 'bhb'; transcript script {script}"
        else:
            head, why = "hi", f"no head for 'bhb'; transcript script {script}, defaulting to hi"
            script = None  # do not second-guess below
        return AlignerChoice(lang, head, True, why)
    else:
        head, why = lang, "own head"

    # transcript in another script than the head (e.g. Perso-Arabic Sindhi, Bengali-script
    # Manipuri): use the default head of the transcript's script
    if script and HEAD_SCRIPT[head] != script:
        alt = _best_head(script, text, vocab_chars)
        if alt is not None:
            return AlignerChoice(lang, alt, True,
                                 f"transcript is {script}, {head!r} head is {HEAD_SCRIPT[head]}")
        return AlignerChoice(lang, None, False, f"no head for script {script}")
    return AlignerChoice(lang, head, head != lang, why)
