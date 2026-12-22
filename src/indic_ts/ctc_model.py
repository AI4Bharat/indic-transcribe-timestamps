"""IndicConformer (ai4bharat/indic-conformer-600m-multilingual) wrapper -> CTC log-probs.

The remote ``model_onnx.py`` only returns text. This wrapper loads the same three
components it uses for CTC (TorchScript preprocessor, encoder.onnx, ctc_decoder.onnx)
and reproduces its CTC path up to the log-probs, without editing the remote code:

    logprobs_full = ctc_decoder(encoder(preprocessor(wav)))      # (B, T, 5633)
    logprobs      = log_softmax(logprobs_full[..., language_mask[lang]])  # (B, T, 257)

Per-language vocab: 256 SentencePiece pieces + blank at index 256. Word starts are
marked with U+2581 ("▁").
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from indic_ts import models_dir

WORD_START = "\u2581"


def default_model_dir() -> Path:
    base = models_dir()
    return base / "indic-conformer-600m-multilingual"


@dataclass(frozen=True)
class CTCOutput:
    log_probs: np.ndarray  # (T, V) float32, log-softmax over the language's V=257 tokens
    frame_duration: float  # seconds per output frame
    blank: int
    lang: str


class IndicConformerCTC:
    def __init__(self, model_dir: str | Path | None = None, device: str | None = None,
                 dither: float = 0.0):
        import onnxruntime as ort

        self.dither = dither
        ort.set_default_logger_severity(3)  # silence per-op cuDNN "Fallback mode" warnings
        self.model_dir = Path(model_dir or default_model_dir())
        assets = self.model_dir / "assets"
        cfg = json.loads((self.model_dir / "config.json").read_text())
        self.blank = int(cfg["BLANK_ID"])

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.preprocessor = torch.jit.load(str(assets / "preprocessor.ts"), map_location=self.device)

        if self.device.type == "cuda":
            ort.preload_dlls()  # pip-installed CUDA/cuDNN libraries
            providers = [
                ("CUDAExecutionProvider", {
                    "device_id": self.device.index or 0,
                    # input length varies per clip; exhaustive conv search per new
                    # shape costs ~0.5 s each time
                    "cudnn_conv_algo_search": "DEFAULT",
                }),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = min(8, os.cpu_count() or 1)
        self.encoder = ort.InferenceSession(str(assets / "encoder.onnx"), so, providers=providers)
        self.ctc_decoder = ort.InferenceSession(str(assets / "ctc_decoder.onnx"), so, providers=providers)

        self.vocab: dict[str, list[str]] = json.loads((assets / "vocab.json").read_text())
        masks = json.loads((assets / "language_masks.json").read_text())
        self.mask_index = {l: np.flatnonzero(np.asarray(m, dtype=bool)) for l, m in masks.items()}
        self.languages = tuple(sorted(self.vocab))

    # -- model -----------------------------------------------------------------

    @torch.inference_mode()
    def encode(self, wav: np.ndarray | torch.Tensor) -> tuple[np.ndarray, int]:
        """16 kHz mono waveform -> encoder outputs (1, D, T) and valid length T."""
        wav = torch.as_tensor(wav, dtype=torch.float32).reshape(1, -1).to(self.device)
        feats, length = self.preprocessor(
            input_signal=wav, length=torch.tensor([wav.shape[-1]], device=self.device))
        out, enc_len = self.encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": feats.cpu().numpy(), "length": length.cpu().numpy()})
        return out, int(enc_len[0])

    def log_probs(self, wav: np.ndarray | torch.Tensor, lang: str, dither: float | None = None) -> CTCOutput:
        """``dither``: std of Gaussian noise added before the preprocessor (fixed seed,
        so results are reproducible). Defaults to ``self.dither``."""
        if lang not in self.mask_index:
            raise ValueError(f"IndicConformer has no head for {lang!r}; have {self.languages}")
        dither = self.dither if dither is None else dither
        if dither > 0:
            x = np.asarray(wav, dtype=np.float32).reshape(-1)
            rng = np.random.default_rng(0)
            wav = x + rng.standard_normal(x.shape[0]).astype(np.float32) * np.float32(dither)
        enc, T = self.encode(wav)
        full = self.ctc_decoder.run(["logprobs"], {"encoder_output": enc})[0][0, :T]  # (T, 5633)
        lp = torch.from_numpy(full[:, self.mask_index[lang]]).log_softmax(dim=-1).numpy()
        n = torch.as_tensor(wav).numel()
        return CTCOutput(lp.astype(np.float32), self.frame_duration(n, T), self.blank, lang)

    @staticmethod
    def frame_duration(n_samples: int, n_frames: int, sr: int = 16000) -> float:
        """80 ms per frame (10 ms hop x 8 subsampling). Verified in M1 on 20 clips:
        T = ceil(n_samples / 1280), so frame i covers [0.08*i, 0.08*(i+1)) s."""
        return 0.08

    # -- vocab / decoding -------------------------------------------------------

    def greedy_decode(self, out: CTCOutput) -> str:
        ids = out.log_probs.argmax(axis=-1)
        keep = [int(t) for i, t in enumerate(ids) if t != out.blank and (i == 0 or t != ids[i - 1])]
        return "".join(self.vocab[out.lang][t] for t in keep).replace(WORD_START, " ").strip()

    def greedy_tokens(self, out: CTCOutput) -> list[int]:
        ids = out.log_probs.argmax(axis=-1)
        return [int(t) for i, t in enumerate(ids) if t != out.blank and (i == 0 or t != ids[i - 1])]

    @lru_cache(maxsize=None)
    def _piece_index(self, lang: str) -> dict[str, int]:
        v = self.vocab[lang]
        # first occurrence wins; index 0 is <unk>, blank is the last entry
        idx: dict[str, int] = {}
        for i, p in enumerate(v):
            if i in (0, self.blank):
                continue
            idx.setdefault(p, i)
        return idx

    def tokenize_word(self, word: str, lang: str) -> list[int] | None:
        """Segment one word (no spaces) into vocab pieces, first piece carrying '▁'.

        The checkpoint ships only piece lists, but AI4Bharat's tokenizers are
        SentencePiece BPE (``tokenizer_spe_bpe_v256``), whose piece order is merge
        priority. So we emulate SentencePiece BPE encoding: start from characters and
        repeatedly merge the adjacent pair whose concatenation has the lowest id.
        Returns None if a character is not in the vocab.
        """
        pieces = self._piece_index(lang)
        sym = [WORD_START] + list(word)
        while len(sym) > 1:
            best_id, best_k = None, -1
            for k in range(len(sym) - 1):
                pid = pieces.get(sym[k] + sym[k + 1])
                if pid is not None and (best_id is None or pid < best_id):
                    best_id, best_k = pid, k
            if best_id is None:
                break
            sym[best_k : best_k + 2] = [sym[best_k] + sym[best_k + 1]]
        if any(p not in pieces for p in sym):
            return None
        return [pieces[p] for p in sym]

    @lru_cache(maxsize=None)
    def vocab_chars(self, lang: str) -> frozenset[str]:
        """Characters appearing in the language's pieces (excluding <unk> and blank)."""
        pieces = [p for i, p in enumerate(self.vocab[lang]) if i not in (0, self.blank)]
        return frozenset("".join(pieces).replace(WORD_START, ""))
