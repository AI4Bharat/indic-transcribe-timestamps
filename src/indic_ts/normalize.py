"""Text normalisation for alignment only. The output transcript is never changed.

Each original (whitespace-separated) word maps to one normalised word, possibly empty.
Empty words (all punctuation, digits, Latin script, ...) are not aligned; they get
interpolated times later.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Collection

EXTRA_PUNCT = frozenset("।॥")


@dataclass(frozen=True)
class NormWord:
    index: int  # position in text.split()
    original: str
    norm: str  # "" if nothing alignable is left


def _is_punct(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return ch in EXTRA_PUNCT or cat[0] in "PSZ" or cat in ("Cc", "Cf")


def normalize_word(word: str, allowed_chars: Collection[str]) -> str:
    """NFC, strip punctuation/symbols, drop characters absent from the aligner vocab.

    Exception: a punctuation mark *inside* a word is kept when the aligner vocab has it
    (Dogri/Bodo write कि'यां, बार'ना, and their heads emit the apostrophe; dropping it
    turned a correctly heard word into p=0.01)."""
    w = unicodedata.normalize("NFC", word)
    letters = [k for k, ch in enumerate(w) if not _is_punct(ch) and ch in allowed_chars]
    first, last = (letters[0], letters[-1]) if letters else (0, -1)
    out = []
    for k, ch in enumerate(w):
        if ch not in allowed_chars:
            continue  # digits, Latin, signs the aligner never emits
        if _is_punct(ch) and not (first < k < last and ch not in EXTRA_PUNCT):
            continue  # punctuation, symbols, spaces, controls, ZWJ/ZWNJ
        out.append(ch)
    return "".join(out)


def strip_optional_marks(word: str) -> str:
    """Remove Arabic-script combining marks (harakat: fatha, kasra, damma, hamza
    below, Kashmiri vowel signs, ...). Optional in writing, but each one is a CTC
    token; used only when the full text has more tokens than the audio has frames
    (fast Kashmiri speech)."""
    return "".join(ch for ch in word if not (
        unicodedata.category(ch) == "Mn" and unicodedata.name(ch, "").startswith("ARABIC")))


def split_words(text: str, allowed_chars: Collection[str]) -> list[NormWord]:
    return [NormWord(i, w, normalize_word(w, allowed_chars)) for i, w in enumerate(text.split())]
