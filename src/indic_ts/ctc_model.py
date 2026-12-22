"""IndicConformer (ai4bharat/indic-conformer-600m-multilingual) wrapper -> CTC log-probs.

Two backends compute the same model (same weights; identical word times in fp32):

- ``nemo`` (default): AI4Bharat's NeMo checkpoint of the model
  (``$MODELS_DIR/indic-conformer-600m-nemo/indicconformer_stt_multi_hybrid_rnnt_600m.nemo``), run by
  an inference-only copy of NeMo's Conformer encoder (``vendor/nemo_conformer.py``; NeMo itself is not
  needed) plus its CTC head (a 1x1 Conv1d). Native PyTorch, fp16 by default: about 4x less encoder
  time per chunk than onnxruntime, with no extra cost for a new input length.
- ``onnx``: the Hugging Face repo's ``encoder.onnx`` + ``ctc_decoder.onnx`` under onnxruntime, fp32.

Both use the repo's TorchScript preprocessor, vocab and language masks:

    logits_full = ctc_head(encoder(preprocessor(wav)))                 # (B, T, 5633)
    logprobs    = log_softmax(logits_full[..., language_mask[lang]])   # (B, T, 257)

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
NEMO_CHECKPOINT = "indic-conformer-600m-nemo/indicconformer_stt_multi_hybrid_rnnt_600m.nemo"
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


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
                 dither: float = 0.0, backend: str = "nemo", dtype: str = "fp16",
                 nemo_path: str | Path | None = None, conv_algo_search: str = "HEURISTIC",
                 warmup: bool = True):
        """``model_dir``: the Hugging Face repo (preprocessor, vocab, language masks, and the
        ONNX graphs for ``backend="onnx"``).

        ``backend="nemo"``: ``nemo_path`` defaults to ``$MODELS_DIR/{NEMO_CHECKPOINT}``.
        ``dtype``: fp16 (default), fp32 or bf16; CPU always uses fp32. Measured against
        onnxruntime fp32 on 1931 words in 22 languages: fp32 gave identical word times;
        fp16 moved 0.2% of words by one 80 ms frame; bf16 moved 2.2%, one of them by 990 ms,
        so avoid bf16.

        ``backend="onnx"``: fp32 only. ``conv_algo_search``: onnxruntime's cuDNN conv
        algorithm search. HEURISTIC is about 10x faster than DEFAULT (25 s chunk: 13 vs 139 ms;
        82 vs 210 ms on a new length) with identical word times. EXHAUSTIVE re-searches every new
        input length (~0.5 s each), and the encoder does not ignore zero padding, so padding to
        fixed lengths is not an option.

        ``warmup``: run a few dummy inputs at load time, so the TorchScript preprocessor's
        one-off optimisation (up to ~0.4 s on the first calls) does not land on real requests."""
        if backend not in ("nemo", "onnx"):
            raise ValueError(f"backend must be 'nemo' or 'onnx', got {backend!r}")
        self.backend = backend
        self.dither = dither
        self.model_dir = Path(model_dir or default_model_dir())
        assets = self.model_dir / "assets"
        cfg = json.loads((self.model_dir / "config.json").read_text())
        self.blank = int(cfg["BLANK_ID"])

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.preprocessor = torch.jit.load(str(assets / "preprocessor.ts"), map_location=self.device)

        if backend == "nemo":
            from .vendor.nemo_conformer import load_from_nemo

            if dtype not in DTYPES:
                raise ValueError(f"dtype must be one of {sorted(DTYPES)}, got {dtype!r}")
            self.dtype = DTYPES[dtype] if self.device.type == "cuda" else torch.float32
            self.nemo_path = Path(nemo_path or models_dir() / NEMO_CHECKPOINT)
            self.encoder, self.ctc_head, _ = load_from_nemo(self.nemo_path, self.device, self.dtype)
        else:
            self.dtype = torch.float32
            self._init_onnx(assets, conv_algo_search)

        self.vocab: dict[str, list[str]] = json.loads((assets / "vocab.json").read_text())
        masks = json.loads((assets / "language_masks.json").read_text())
        self.mask_index = {l: np.flatnonzero(np.asarray(m, dtype=bool)) for l, m in masks.items()}
        self._mask_index_t: dict[str, torch.Tensor] = {}
        self.languages = tuple(sorted(self.vocab))
        if warmup and self.device.type == "cuda":
            self.warmup()

    def _init_onnx(self, assets: Path, conv_algo_search: str) -> None:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)  # silence per-op cuDNN "Fallback mode" warnings
        if self.device.type == "cuda":
            ort.preload_dlls()  # pip-installed CUDA/cuDNN libraries
            providers = [
                ("CUDAExecutionProvider", {
                    "device_id": self.device.index or 0,
                    "cudnn_conv_algo_search": conv_algo_search,
                }),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = min(8, os.cpu_count() or 1)
        self.onnx_encoder = ort.InferenceSession(str(assets / "encoder.onnx"), so, providers=providers)
        self.onnx_ctc_decoder = ort.InferenceSession(str(assets / "ctc_decoder.onnx"), so, providers=providers)

    def warmup(self, n: int = 4) -> None:
        """A few calls with different lengths: settles the TorchScript profiling
        executor (and onnxruntime's memory arena) before real audio arrives."""
        rng = np.random.default_rng(0)
        for k in range(n):
            self.logits((rng.standard_normal(16000 * (3 + 7 * k)) * 0.01).astype(np.float32))
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # -- model -----------------------------------------------------------------

    @torch.inference_mode()
    def logits(self, wav: np.ndarray | torch.Tensor) -> torch.Tensor:
        """16 kHz mono waveform -> CTC output over all 22 languages, (T, 5633) float32
        on ``self.device``, valid frames only. Per language: slice + log_softmax."""
        wav = torch.as_tensor(wav, dtype=torch.float32).reshape(1, -1).to(self.device)
        feats, length = self.preprocessor(
            input_signal=wav, length=torch.tensor([wav.shape[-1]], device=self.device))
        if self.backend == "nemo":
            enc, enc_len = self.encoder(feats.to(self.dtype), length)
            T = int(enc_len[0])
            return self.ctc_head(enc[:, :, :T])[0].transpose(0, 1).float()
        out, enc_len = self.onnx_encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": feats.cpu().numpy(), "length": length.cpu().numpy()})
        T = int(enc_len[0])
        full = self.onnx_ctc_decoder.run(["logprobs"], {"encoder_output": out})[0][0, :T]
        return torch.from_numpy(full).to(self.device)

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
        full = self.logits(wav)
        idx = self._mask_index_t.get(lang)
        if idx is None:
            idx = self._mask_index_t[lang] = torch.as_tensor(self.mask_index[lang], device=self.device)
        lp = full.index_select(1, idx).log_softmax(dim=-1).cpu().numpy()
        n = torch.as_tensor(wav).numel()
        return CTCOutput(lp.astype(np.float32), self.frame_duration(n, lp.shape[0]), self.blank, lang)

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
