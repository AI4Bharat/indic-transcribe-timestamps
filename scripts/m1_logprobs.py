"""M1: get CTC log-probs out of IndicConformer and check them.

Checks:
  1. our wrapper's greedy decode == remote model(wav, lang, "ctc") text
  2. frame duration: audio seconds / T
  3. vocab size and blank id per language
  4. our piece segmentation vs the model's own (greedy) segmentation

Usage: CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/m1_logprobs.py data/samples/*_ivr_0*.wav
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from indic_ts.ctc_model import WORD_START, IndicConformerCTC


def main(paths: list[str]) -> None:
    m = IndicConformerCTC(backend="onnx")  # M1 checks equality with the remote ONNX model
    print(f"blank id {m.blank}; languages ({len(m.languages)}): {' '.join(m.languages)}")
    sizes = {l: len(v) for l, v in m.vocab.items()}
    print("vocab sizes:", sorted(set(sizes.values())), "| blank token string per lang:",
          sorted({repr(v[m.blank]) for v in m.vocab.values()}))

    # remote implementation, for the equivalence check only
    sys.path.insert(0, str(m.model_dir))
    from model_onnx import IndicASRConfig, IndicASRModel
    remote = IndicASRModel(IndicASRConfig(ts_folder=str(m.model_dir), FRAME_DURATION_MS=0.08))

    ratios, n_same, words_total, words_same = [], 0, 0, 0
    for p in paths:
        lang = json.loads(Path(p).with_suffix(".json").read_text())["lang"]
        wav, sr = sf.read(p, dtype="float32")
        dur = len(wav) / sr
        t0 = time.time()
        out = m.log_probs(wav, lang)
        dt = time.time() - t0
        T, V = out.log_probs.shape
        ours = m.greedy_decode(out)
        ref = remote(torch.from_numpy(wav)[None], lang, "ctc")
        same = ours == ref
        n_same += same
        ratios.append(dur / T)
        # row sums of exp(log_probs) should be 1
        rowsum = np.exp(out.log_probs).sum(-1)

        # segmentation check: model's own token sequence, split into words
        toks = m.greedy_tokens(out)
        model_words, cur = [], []
        for t in toks:
            if m.vocab[lang][t].startswith(WORD_START) and cur:
                model_words.append(cur); cur = []
            cur.append(t)
        if cur:
            model_words.append(cur)
        for w in model_words:
            text = "".join(m.vocab[lang][t] for t in w).replace(WORD_START, "")
            if not text:
                continue
            words_total += 1
            words_same += m.tokenize_word(text, lang) == w

        print(f"{Path(p).name}: dur {dur:.2f}s T={T} V={V} dur/T={dur / T * 1000:.1f}ms "
              f"rowsum∈[{rowsum.min():.4f},{rowsum.max():.4f}] match_remote={same} [{dt:.2f}s]")
        if not same:
            print("   ours  :", ours, "\n   remote:", ref)

    print(f"\ngreedy text identical to remote model: {n_same}/{len(paths)}")
    print(f"seconds per frame (dur/T): min {min(ratios) * 1000:.1f} ms, max {max(ratios) * 1000:.1f} ms, "
          f"mean {np.mean(ratios) * 1000:.2f} ms")
    print(f"our segmentation == model's own segmentation: {words_same}/{words_total} words "
          f"({100 * words_same / max(1, words_total):.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1:])
