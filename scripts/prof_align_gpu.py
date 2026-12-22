"""GPU profile of the IndicConformer aligner path: per-stage timings and ORT node placement."""
import json, time, glob, os
import numpy as np, torch
from indic_ts.audio import load_audio
from indic_ts.ctc_model import IndicConformerCTC
from indic_ts.compact import compact_pauses
from indic_ts import pipeline as P

wav = load_audio("data/samples/hi_ivr_long.wav")
d = json.load(open("out/m3/hi_ivr_long.json"))
words = [w for s in d["segments"] for w in s["words"]]
ctc = IndicConformerCTC(device="cuda", backend="onnx")
print("encoder providers:", ctc.onnx_encoder.get_providers())
SR = 16000
sync = torch.cuda.synchronize

def stages(x):
    w = torch.as_tensor(x).reshape(1, -1).cuda(); sync()
    t0 = time.perf_counter()
    f, l = ctc.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device="cuda")); sync()
    t1 = time.perf_counter(); fn, ln = f.cpu().numpy(), l.cpu().numpy(); t2 = time.perf_counter()
    o, el = ctc.onnx_encoder.run(["outputs", "encoded_lengths"], {"audio_signal": fn, "length": ln}); t3 = time.perf_counter()
    lp = ctc.onnx_ctc_decoder.run(["logprobs"], {"encoder_output": o})[0]; t4 = time.perf_counter()
    return t1 - t0, t2 - t1, t3 - t2, t4 - t3

chunks = d["chunks"]
print("\n-- per-stage (ms), each chunk = new length --")
for c in chunks[:6]:
    a, b = int(c["start"] * SR) - 3200, int(c["end"] * SR) + 3200
    x = wav[max(a, 0):b]
    s1 = stages(x); s2 = stages(x)
    print(f"{len(x)/SR:5.1f}s first: " + " ".join(f"{v*1e3:6.1f}" for v in s1) +
          " | same shape again: " + " ".join(f"{v*1e3:6.1f}" for v in s2) + "   (preproc, to-cpu, encoder, ctc_dec)")

print("\n-- full align_chunk per chunk (s), warm --")
tot = 0
for c in chunks:
    a, b = int(c["start"] * SR), int(c["end"] * SR)
    text = " ".join(w["word"] for w in words if c["start"] <= (w["start"] + w["end"]) / 2 <= c["end"])
    pa, pb = max(0, a - 3200), min(len(wav), b + 3200)
    t0 = time.perf_counter()
    P.align_chunk(ctc, wav[pa:pb], text, "hi", offset=pa / SR, bounds=(a / SR, b / SR))
    dt = time.perf_counter() - t0; tot += dt
print(f"total align over {len(chunks)} chunks (2nd time, shapes seen): {tot:.2f}s")

# ORT profiling: node placement + top ops
so_mod = __import__("onnxruntime")
so = so_mod.SessionOptions(); so.enable_profiling = True; so.log_severity_level = 3
sess = so_mod.InferenceSession(str(ctc.model_dir / "assets/encoder.onnx"), so,
        providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}), "CPUExecutionProvider"])
x = wav[: int(25 * SR)]
w = torch.as_tensor(x).reshape(1, -1).cuda()
f, l = ctc.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device="cuda"))
for _ in range(3):
    sess.run(["outputs", "encoded_lengths"], {"audio_signal": f.cpu().numpy(), "length": l.cpu().numpy()})
prof = sess.end_profiling()
ev = json.load(open(prof))
nodes = [e for e in ev if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
from collections import Counter, defaultdict
prov = Counter(e["args"].get("provider") for e in nodes)
print("\nnode executions by provider (3 runs):", dict(prov))
dur = defaultdict(float)
for e in nodes: dur[(e["args"].get("provider"), e["args"].get("op_name"))] += e["dur"] / 3e3
print("top ops by time per run (ms):")
for k, v in sorted(dur.items(), key=lambda kv: -kv[1])[:15]: print(f"  {k}: {v:.1f}")
cpu_ops = Counter(e["args"].get("op_name") for e in nodes if e["args"].get("provider") == "CPUExecutionProvider")
print("ops on CPU:", dict(cpu_ops))
sessev = [e for e in ev if e.get("cat") == "Session" and e["name"] == "model_run"]
print("model_run (ms):", [round(e["dur"]/1e3,1) for e in sessev])
os.remove(prof)
