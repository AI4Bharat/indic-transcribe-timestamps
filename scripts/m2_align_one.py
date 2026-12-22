"""M2: word timestamps for one short clip (no chunking).

For each clip writes to out/m2/<stem>/:
  result.json      text + word timings
  labels.txt       Audacity label track (File > Import > Labels)
  words/NN_<w>.wav one cut per word, for listening

Usage: CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/m2_align_one.py data/samples/hi_ivr_04.wav [...]
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import soundfile as sf

from indic_ts.asr import IndicTranscribeASR
from indic_ts.ctc_model import IndicConformerCTC
from indic_ts.pipeline import align_chunk, align_text

OUT = Path("out/m2")


def main(paths: list[str]) -> None:
    asr = IndicTranscribeASR()
    ctc = IndicConformerCTC()
    for p in paths:
        p = Path(p)
        meta = json.loads(p.with_suffix(".json").read_text())
        lang = meta["lang"]
        wav, sr = sf.read(p, dtype="float32")
        dur = len(wav) / sr
        text = asr.transcribe_chunk(wav, lang)
        out = ctc.log_probs(wav, lang)
        # raw = plain CTC Viterbi spans (no pause compaction, no silence penalty, no refinement)
        raw = align_text(ctc, out, text, chunk_duration=dur, refine=False)
        words = align_chunk(ctc, wav, text, lang)  # what the pipeline uses
        assert " ".join(w.word for w in words) == " ".join(text.split())

        d = OUT / p.stem
        (d / "words").mkdir(parents=True, exist_ok=True)
        for f in (d / "words").glob("*.wav"):
            f.unlink()
        (d / "result.json").write_text(json.dumps(
            {"audio": str(p), "duration": round(dur, 3), "lang": lang, "text": text,
             "reference": meta["text"], "words": [w.to_dict() for w in words],
             "raw_ctc_words": [w.to_dict() for w in raw]},
            ensure_ascii=False, indent=2))
        (d / "labels.txt").write_text("".join(
            f"{w.start:.3f}\t{w.end:.3f}\t{w.word}\n" for w in words))
        (d / "labels_raw_ctc.txt").write_text("".join(
            f"{w.start:.3f}\t{w.end:.3f}\t{w.word}\n" for w in raw))

        print(f"\n=== {p.name}  ({dur:.2f}s, {lang})")
        print(f"REF: {meta['text']}\nASR: {text}\n")
        print(f"{'#':>2}  {'word':<16} {'start':>6} {'end':>6} {'dur':>5}  {'score':>6}  {'p≈':>4}   raw CTC span")
        for i, (w, r) in enumerate(zip(words, raw)):
            sc = "" if w.score is None else f"{w.score:6.2f}"
            pr = "" if w.score is None else f"{math.exp(w.score):.2f}"
            flag = "  (interpolated)" if w.interpolated else ""
            print(f"{i:2d}  {w.word:<16} {w.start:6.2f} {w.end:6.2f} {w.end - w.start:5.2f}  {sc:>6}  {pr:>4}"
                  f"   {r.start:5.2f}-{r.end:5.2f}{flag}")
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", str(p), "-ss", f"{w.start:.3f}",
                 "-to", f"{w.end:.3f}", str(d / "words" / f"{i:02d}_{w.word}.wav")], check=True)
        print(f"\nwrote {d}/ (result.json, labels.txt, words/*.wav)")


if __name__ == "__main__":
    main(sys.argv[1:])
