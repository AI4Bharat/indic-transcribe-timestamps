"""Indic-Transcribe-Core wrapper (bodhan-ai/indic-transcribe-core, HF Transformers path).

Never uses NeMo's timestamps=True (see CLAUDE.md). Chunks are decoded the same way the
model's own ``long_form.transcribe_long`` decodes them (``_decode_guarded``: greedy,
512 new tokens, split-and-retry on repetition loops), but we keep chunk boundaries.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from indic_ts import models_dir

SR = 16000


def default_model_dir() -> Path:
    base = models_dir()
    return base / "indic-transcribe-core"


class IndicTranscribeASR:
    def __init__(self, model_dir: str | Path | None = None, device: str | None = None):
        self.model_dir = Path(model_dir or default_model_dir())
        if str(self.model_dir) not in sys.path:
            sys.path.insert(0, str(self.model_dir))  # the model code ships in the download
        import long_form
        from indic_transcribe import LANGUAGES, IndicTranscribe

        self._long_form = long_form
        self.model = IndicTranscribe.from_pretrained(str(self.model_dir), device=device)
        # LANGUAGES lists 27 codes, but this checkpoint's tokenizer has no prompt token
        # for bgc (Haryanvi) or hne (Chhattisgarhi): they come from another checkpoint
        # line (see tokenization_indic_canary.PROMPT_LANGS). Keep only usable codes.
        self.languages = tuple(l for l in LANGUAGES if self._has_prompt(l))
        self.unsupported = tuple(l for l in LANGUAGES if l not in self.languages)

    def _has_prompt(self, lang: str) -> bool:
        try:
            self.model.tokenizer.encode_prompt(lang)
            return True
        except ValueError:
            return False

    def transcribe_chunk(self, wav: np.ndarray | torch.Tensor, lang: str, mode: str = "native") -> str:
        """One piece of <= 30 s of 16 kHz mono audio -> text."""
        self.check_lang(lang)
        piece = torch.as_tensor(wav, dtype=torch.float32).reshape(-1)
        kw = {"max_new_tokens": self._long_form.CHUNK_MAX_NEW_TOKENS}
        return self._long_form._decode_guarded(self.model, piece, lang, mode, kw).strip()

    def check_lang(self, lang: str) -> None:
        if lang in self.unsupported:
            raise ValueError(
                f"Indic-Transcribe-Core lists {lang!r} but this checkpoint has no <|{lang}|> "
                f"prompt token, so it cannot transcribe it. Usable: {', '.join(self.languages)}")
        if lang not in self.languages:
            raise ValueError(f"unknown lang {lang!r}; expected one of {', '.join(self.languages)}")

    def split_on_silence(self, wav: np.ndarray | torch.Tensor) -> list[tuple[int, int]]:
        """The model's own long-form splitter: (start, end) sample pairs, each <= 30 s."""
        return self._long_form.split_on_silence(torch.as_tensor(wav, dtype=torch.float32).reshape(-1))
