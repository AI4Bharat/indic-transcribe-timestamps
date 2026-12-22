"""Align the same ITC text with two IndicConformerCTC configurations and compare word times.

Clips: the 110 M4 clips (ITC text from out/m4/<lang>.json) and the 13 chunks of the
M3 long file (ITC text reconstructed from out/m3/hi_ivr_long.json).
Usage: scripts/compare_aligner_configs.py <conv_algo_a> <conv_algo_b>
"""
import glob, json, sys, time
from pathlib import Path
import numpy as np
from indic_ts.audio import load_audio
from indic_ts.ctc_model import IndicConformerCTC
from indic_ts.pipeline import align_chunk

A, B = sys.argv[1], sys.argv[2]
ctc_a = IndicConformerCTC(device="cuda", backend="onnx", conv_algo_search=A)
ctc_b = IndicConformerCTC(device="cuda", backend="onnx", conv_algo_search=B)
SR = 16000

jobs = []  # (name, wav, text, lang, offset, bounds)
for f in sorted(glob.glob("out/m4/*.json")):
    for c in json.load(open(f)):
        if not c.get("aligner_lang") or not c.get("asr"):
            continue
        wav = load_audio(f"data/samples/{Path(c['clip']).stem}.wav")
        jobs.append((Path(c["clip"]).stem, wav, c["asr"], c["aligner_lang"], 0.0, None))
long = load_audio("data/samples/hi_ivr_long.wav")
d = json.load(open("out/m3/hi_ivr_long.json"))
ws = [w for s in d["segments"] for w in s["words"]]
for k, c in enumerate(d["chunks"]):
    a, b = int(c["start"] * SR), int(c["end"] * SR)
    pa, pb = max(0, a - 3200), min(len(long), b + 3200)
    text = " ".join(w["word"] for w in ws if c["start"] <= (w["start"] + w["end"]) / 2 <= c["end"])
    jobs.append((f"hi_long_chunk{k:02d}", long[pa:pb], text, "hi", pa / SR, (a / SR, b / SR)))

ds, de, dsc, t_a, t_b, worst, nw = [], [], [], 0.0, 0.0, [], 0
per_lang = {}
for name, wav, text, lang, off, bnd in jobs:
    t0 = time.perf_counter(); wa = align_chunk(ctc_a, wav, text, lang, offset=off, bounds=bnd); t_a += time.perf_counter() - t0
    t0 = time.perf_counter(); wb = align_chunk(ctc_b, wav, text, lang, offset=off, bounds=bnd); t_b += time.perf_counter() - t0
    assert [w.word for w in wa] == [w.word for w in wb]
    for x, y in zip(wa, wb):
        s, e = abs(x.start - y.start), abs(x.end - y.end)
        ds.append(s); de.append(e); nw += 1
        if x.score is not None and y.score is not None:
            dsc.append(abs(np.exp(x.score) - np.exp(y.score)))
        per_lang.setdefault(lang, []).append(max(s, e))
        worst.append((max(s, e), name, x.word, round(x.start, 3), round(y.start, 3), round(x.end, 3), round(y.end, 3)))

ds, de = np.array(ds) * 1e3, np.array(de) * 1e3
print(f"{len(jobs)} pieces, {nw} words. {A} vs {B}")
print(f"start |diff| ms: identical {np.mean(ds < 1e-6)*100:.1f}%  median {np.median(ds):.1f}  p95 {np.percentile(ds,95):.1f}  max {ds.max():.1f}  >=80ms(1 frame) {np.mean(ds>=79.9)*100:.2f}%")
print(f"end   |diff| ms: identical {np.mean(de < 1e-6)*100:.1f}%  median {np.median(de):.1f}  p95 {np.percentile(de,95):.1f}  max {de.max():.1f}  >=80ms(1 frame) {np.mean(de>=79.9)*100:.2f}%")
print(f"confidence |diff|: median {np.median(dsc):.4f}  max {np.max(dsc):.4f}")
print("words moved (start or end), per language:", {l: int(sum(1 for v in vs if v > 1e-6)) for l, vs in sorted(per_lang.items())})
print("worst 10 (diff s, piece, word, start A, start B, end A, end B):")
for w in sorted(worst, reverse=True)[:10]:
    print("  ", w)
print(f"align time: {A} {t_a:.2f}s, {B} {t_b:.2f}s")
