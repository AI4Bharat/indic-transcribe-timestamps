"""M3: long audio. Chunking, offsets, padding, stitching.

Runs the pipeline on a long file and checks:
  1. output text == Indic-Transcribe-Core's own long_form.transcribe_long text
  2. invariants: monotonic, non-overlapping, within [0, duration], words == text.split()
  3. (if <stem>.json has an "utterances" manifest, as hi_ivr_long does) for every
     utterance: first-word start vs speech onset, last-word end vs speech offset.
     Onset/offset come from signal energy inside the utterance (clean audio).

Usage: CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/m3_long.py data/samples/hi_ivr_long.wav
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from indic_ts.audio import load_audio
from indic_ts.pipeline import Pipeline

OUT = Path("out/m3")


def speech_bounds(wav: np.ndarray, a: float, b: float, sr: int = 16000) -> tuple[float, float]:
    """First/last 10 ms frame within [a, b] whose energy is within 40 dB of the max."""
    seg = wav[int(a * sr): int(b * sr)]
    hop = sr // 100
    n = len(seg) // hop
    db = 20 * np.log10(np.sqrt((seg[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    v = np.flatnonzero(db > db.max() - 40)
    return a + v[0] / 100, a + (v[-1] + 1) / 100


def check_invariants(tr) -> list[str]:
    errs = []
    words = tr.words
    if [w.word for w in words] != tr.text.split():
        errs.append("words != text.split()")
    for w in words:
        if not (0 <= w.start <= w.end <= tr.duration + 1e-6):
            errs.append(f"bad span {w}")
    for a, b in zip(words, words[1:]):
        if a.end > b.start + 1e-6:
            errs.append(f"overlap: {a.word} {a.start:.2f}-{a.end:.2f} / {b.word} {b.start:.2f}-{b.end:.2f}")
    return errs


def main(path: str) -> None:
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    lang = meta["lang"]
    pipe = Pipeline()

    wav = load_audio(path)
    pipe.run(wav[: 16000 * 5], lang)  # warm-up
    t0 = time.time()
    tr = pipe.run(path, lang)
    elapsed = time.time() - t0
    asr_s = sum(c["asr_s"] for c in tr.chunks)
    align_s = sum(c["align_s"] for c in tr.chunks)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{path.stem}.json").write_text(json.dumps(tr.to_dict(include_chunks=True), ensure_ascii=False, indent=2))
    (OUT / f"{path.stem}_labels.txt").write_text(
        "".join(f"{w.start:.3f}\t{w.end:.3f}\t{w.word}\n" for w in tr.words))

    words = tr.words
    n_interp = sum(w.interpolated for w in words)
    print(f"\n{path.name}: {tr.duration:.1f}s, {len(tr.chunks)} chunks, {len(words)} words, "
          f"{len(tr.segments)} segments, {n_interp} interpolated")
    print(f"time: {elapsed:.1f}s total (ASR {asr_s:.1f}s, align {align_s:.1f}s) "
          f"= {tr.duration / elapsed:.0f}x real time")
    print("chunks:", ", ".join(f"{c['start']:.1f}-{c['end']:.1f}" for c in tr.chunks))

    # 1. text equals the model's own long-form output
    sys.path.insert(0, str(pipe.asr.model_dir))
    from long_form import transcribe_long
    ref_long = transcribe_long(pipe.asr.model, str(path), lang=lang)
    print(f"\n[1] text == long_form.transcribe_long: {tr.text == ref_long}")
    if tr.text != ref_long:
        print("    ours:", tr.text[:300], "\n    theirs:", ref_long[:300])

    # 2. invariants
    errs = check_invariants(tr)
    print(f"[2] invariants: {'OK' if not errs else f'{len(errs)} problems'}")
    for e in errs[:10]:
        print("    ", e)

    # 3. utterance boundaries
    utts = meta.get("utterances")
    if not utts:
        return
    mids = np.array([(w.start + w.end) / 2 for w in words])
    start_err, end_err, rows = [], [], []
    for k, u in enumerate(utts):
        on, off = speech_bounds(wav, u["start"], u["end"])
        in_u = [w for w, m in zip(words, mids) if u["start"] - 0.4 <= m < u["end"] + 0.4]
        if not in_u:
            rows.append((k, on, off, None, None, 0, len(u["text"].split())))
            continue
        se, ee = in_u[0].start - on, in_u[-1].end - off
        start_err.append(se); end_err.append(ee)
        rows.append((k, on, off, se, ee, len(in_u), len(u["text"].split())))
    se, ee = np.abs(start_err), np.abs(end_err)
    print(f"[3] utterance boundaries ({len(start_err)}/{len(utts)} utterances with words):")
    print(f"    first-word start vs speech onset : mean |err| {se.mean() * 1000:.0f} ms, "
          f"median {np.median(se) * 1000:.0f} ms, max {se.max() * 1000:.0f} ms, "
          f"<=100ms {np.mean(se <= 0.1) * 100:.0f}%, <=200ms {np.mean(se <= 0.2) * 100:.0f}%")
    print(f"    last-word end vs speech offset   : mean |err| {ee.mean() * 1000:.0f} ms, "
          f"median {np.median(ee) * 1000:.0f} ms, max {ee.max() * 1000:.0f} ms, "
          f"<=100ms {np.mean(ee <= 0.1) * 100:.0f}%, <=200ms {np.mean(ee <= 0.2) * 100:.0f}%")
    print(f"    {'utt':>3} {'onset':>7} {'offset':>7} {'Δstart':>7} {'Δend':>7} {'words':>5} {'ref':>4}")
    for k, on, off, s, e, nw, nr in rows:
        fs = "   --  " if s is None else f"{s * 1000:+6.0f}ms"
        fe = "   --  " if e is None else f"{e * 1000:+6.0f}ms"
        print(f"    {k:3d} {on:7.2f} {off:7.2f} {fs} {fe} {nw:5d} {nr:4d}")


if __name__ == "__main__":
    main(sys.argv[1])
