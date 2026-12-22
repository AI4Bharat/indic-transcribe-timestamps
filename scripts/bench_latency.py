"""End-to-end latency: plain transcription (ITC's transcribe_long) vs the timestamp pipeline.

Models are loaded once; one warm-up run, then N timed runs of each variant, interleaved.
Usage: scripts/bench_latency.py audio.wav lang [N] [--with-default]
  --with-default  also time the old cudnn_conv_algo_search=DEFAULT aligner
"""
import statistics as st, sys, time
import torch
from indic_ts.audio import load_audio
from indic_ts.asr import IndicTranscribeASR
from indic_ts.ctc_model import IndicConformerCTC
from indic_ts.pipeline import Pipeline

args = [a for a in sys.argv[1:] if not a.startswith("--")]
path, lang = args[0], args[1]
N = int(args[2]) if len(args) > 2 else 3
wav = load_audio(path); dur = len(wav) / 16000
asr = IndicTranscribeASR(device="cuda")
onnx = IndicConformerCTC(device="cuda", backend="onnx")  # HEURISTIC
nemo = IndicConformerCTC(device="cuda")  # default: vendored NeMo encoder, fp16
pipes = {}
if "--with-default" in sys.argv:
    pipes["timestamps, onnx DEFAULT, serial"] = Pipeline(
        asr=asr, ctc=IndicConformerCTC(device="cuda", backend="onnx", conv_algo_search="DEFAULT"), overlap=False)
pipes["timestamps, onnx, serial"] = Pipeline(asr=asr, ctc=onnx, overlap=False)
pipes["timestamps, onnx, overlap"] = Pipeline(asr=asr, ctc=onnx, overlap=True)
pipes["timestamps, nemo fp16, serial"] = Pipeline(asr=asr, ctc=nemo, overlap=False)
pipes["timestamps, nemo fp16, overlap"] = Pipeline(asr=asr, ctc=nemo, overlap=True)

def plain():
    return asr._long_form.transcribe_long(asr.model, wav, lang)

res = {"plain transcribe_long": []} | {k: [] for k in pipes}
parts = {k: [] for k in pipes}
outs = {k: [] for k in pipes}
for it in range(N + 1):
    torch.cuda.synchronize(); t0 = time.perf_counter(); plain(); torch.cuda.synchronize()
    t = time.perf_counter() - t0
    if it: res["plain transcribe_long"].append(t)
    for k, p in pipes.items():
        torch.cuda.synchronize(); t0 = time.perf_counter(); tr = p.run(wav, lang); torch.cuda.synchronize()
        t = time.perf_counter() - t0
        if it:
            res[k].append(t); outs[k].append(tr)
            parts[k].append((sum(c["asr_s"] for c in tr.chunks), sum(c["align_s"] for c in tr.chunks), len(tr.chunks)))
    print(f"run {it}{' (warm-up)' if not it else ''} done", flush=True)

base = st.median(res["plain transcribe_long"])
print(f"\naudio {dur:.1f}s ({dur/60:.2f} min), lang {lang}, {N} runs, median wall time")
for k, v in res.items():
    extra = "" if k.startswith("plain") else f"   +{st.median(v) - base:.2f}s (+{(st.median(v)/base - 1)*100:.0f}%) vs plain"
    print(f"  {k:34s} {st.median(v):6.2f}s  (runs {', '.join(f'{x:.2f}' for x in v)})  RTFx {dur/st.median(v):5.1f}{extra}")
    if k in parts:
        a = st.median(x[0] for x in parts[k]); b = st.median(x[1] for x in parts[k])
        print(f"  {'':34s} ASR {a:.2f}s, alignment {b:.2f}s summed over {parts[k][0][2]} chunks")

# same output? compare serial vs overlap runs whose transcripts are identical (ITC is not deterministic)
ser, ovl = outs["timestamps, nemo fp16, serial"], outs["timestamps, nemo fp16, overlap"]
pairs = [(x, y) for x in ser for y in ovl if x.text == y.text]
if pairs:
    x, y = pairs[0]
    wx = [(w.word, w.start, w.end, w.score) for w in x.words]
    wy = [(w.word, w.start, w.end, w.score) for w in y.words]
    print(f"serial vs overlap, same transcript: {len(wx)} words, identical word times and scores: {wx == wy}")
else:
    print("serial vs overlap: no pair of runs with identical transcripts (ITC nondeterminism)")
print(f"peak torch GPU memory: {torch.cuda.max_memory_allocated()/2**30:.1f} GiB (onnxruntime not included)")
